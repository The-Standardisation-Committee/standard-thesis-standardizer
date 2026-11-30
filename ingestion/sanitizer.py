"""Lexical sanitization and NLP normalization for Information Retrieval (FR-03)."""

import re
from typing import List, Set


class TextSanitizer:
    """Repairs PDF copy-paste artifacts and normalizes tokens for TF-IDF indexing."""

    LIGATURE_MAP = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
    }

    FALLBACK_STOPWORDS: Set[str] = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with", "we", "our", "this",
    }

    def __init__(self) -> None:
        self._lemmatizer = None
        self._stopwords: Set[str] = set(self.FALLBACK_STOPWORDS)
        self._init_nltk_resources()

    def _init_nltk_resources(self) -> None:
        """Loads NLTK WordNetLemmatizer and stopwords if corpora are available locally."""
        try:
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer

            lemmatizer = WordNetLemmatizer()
            # Trigger lookup once to verify wordnet data is installed
            lemmatizer.lemmatize("systems")
            self._lemmatizer = lemmatizer
            self._stopwords = set(stopwords.words("english"))
        except (ImportError, LookupError):
            # Graceful fallback for offline CI runners without downloaded NLTK data
            self._lemmatizer = None

    def clean(self, raw_text: str) -> str:
        """Sanitizes raw academic prose while preserving paragraph boundaries."""
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

        # 1. Expand Unicode typographic ligatures (e.g., 'ﬁ' -> 'fi', 'ﬂ' -> 'fl')
        for ligature, replacement in self.LIGATURE_MAP.items():
            text = text.replace(ligature, replacement)

        # 2. Rejoin words broken across line breaks (e.g., "hyphen-\nated" -> "hyphenated")
        text = re.sub(r"([A-Za-z])-\n+([A-Za-z])", r"\1\2", text)

        # 3. Strip isolated page numbers surrounded by newlines
        text = re.sub(r"\n\s*\d{1,4}\s*\n", "\n", text)

        # 4. Collapse redundant horizontal whitespace while keeping paragraph breaks
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def normalize_for_retrieval(self, text: str) -> List[str]:
        """Applies lexical normalization (lowercasing, stopword filtering, lemmatization)."""
        cleaned = self.clean(text).lower()
        raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned)

        normalized: List[str] = []
        for token in raw_tokens:
            if len(token) <= 2 or token in self._stopwords:
                continue
            if self._lemmatizer is not None:
                token = self._lemmatizer.lemmatize(token)
            elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
                token = token[:-1]
            normalized.append(token)

        return normalized


def sanitize_text(raw_text: str) -> str:
    """Module-level wrapper required by CI/CD unit tests."""
    return TextSanitizer().clean(raw_text)