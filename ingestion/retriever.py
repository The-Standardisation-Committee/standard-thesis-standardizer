"""Vector space ISO corpus indexing and cosine-similarity ranking (FR-05)."""

from typing import Any, Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ingestion.sanitizer import TextSanitizer


class ISORetriever:
    """Indexes config/iso_corpus.json using TF-IDF bigrams and ranks top-k matches."""

    def __init__(self, corpus: List[Dict[str, Any]]) -> None:
        """Fits an L2-normalized TF-IDF unigram+bigram vectorizer over the ISO corpus."""
        self.corpus = corpus
        self.sanitizer = TextSanitizer()
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.sanitizer.normalize_for_retrieval,
            token_pattern=None,
            ngram_range=(1, 2),
            norm="l2",
        )
        self.corpus_texts = [self._build_corpus_doc(entry) for entry in corpus]
        self.corpus_matrix = (
            self.vectorizer.fit_transform(self.corpus_texts) if self.corpus_texts else None
        )

    @staticmethod
    def _build_corpus_doc(entry: Dict[str, Any]) -> str:
        """Concatenates iso_id, title, scope_summary, and clause summaries for indexing."""
        clauses_text = " ".join(
            f"{clause.get('heading', '')} {clause.get('summary', '')}"
            for clause in entry.get("clauses", [])
        )
        return (
            f"{entry.get('iso_id', '')} {entry.get('title', '')} "
            f"{entry.get('scope_summary', '')} {clauses_text}"
        ).strip()

    def rank(self, sections: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        """Ranks candidate ISO standards against paper sections via L2 cosine similarity.

        Also populates each section's 'top_section_iso_ids' field with its highest-scoring match.
        """
        if not self.corpus or self.corpus_matrix is None or not sections or top_k <= 0:
            return []

        # Tag each individual section with its top-matching ISO standard
        for section in sections:
            sec_text = section.get("raw_text", "")
            if not sec_text.strip():
                section["top_section_iso_ids"] = []
                continue
            sec_vec = self.vectorizer.transform([sec_text])
            sec_scores = cosine_similarity(sec_vec, self.corpus_matrix).flatten()
            best_idx = int(sec_scores.argmax())
            if sec_scores[best_idx] > 0.0:
                section["top_section_iso_ids"] = [self.corpus[best_idx]["iso_id"]]
            else:
                section["top_section_iso_ids"] = []

        # Compute document-level cosine similarity across all combined sections
        full_query = " ".join(sec.get("raw_text", "") for sec in sections)
        query_vec = self.vectorizer.transform([full_query])
        scores = cosine_similarity(query_vec, self.corpus_matrix).flatten()

        ranked_indices = scores.argsort()[::-1][:top_k]
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            entry = self.corpus[int(idx)]
            score = max(0.0, min(1.0, float(scores[int(idx)])))
            results.append(
                {
                    "iso_id": entry["iso_id"],
                    "title": entry["title"],
                    "similarity_score": round(score, 4),
                    "matched_clauses": entry.get("clauses", []),
                }
            )
        return results


def rank_iso_standards(
    sections: List[Dict[str, Any]], corpus: List[Dict[str, Any]], top_k: int = 3
) -> List[Dict[str, Any]]:
    """Module-level wrapper required by CI/CD unit tests."""
    return ISORetriever(corpus).rank(sections, top_k=top_k)