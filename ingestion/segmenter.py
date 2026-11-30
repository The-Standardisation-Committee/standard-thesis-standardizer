"""Academic section segmentation, role classification, and reference extraction (FR-04)."""

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class PaperSection:
    """Represents a single logical section in Contract 1 (parsed_paper.json)."""

    section_id: str
    original_heading: str
    inferred_role: str  # One of: abstract, intro, methods, results, references, unknown
    raw_text: str
    estimated_tokens: int
    top_section_iso_ids: List[str]


class SectionSegmenter:
    """Splits sanitized paper text into role-tagged sections and isolates bibliography."""

    HEADING_PATTERN = re.compile(
        r"^(?:(?:\d+(?:\.\d+)*\.?\s+)?(?:"
        r"Abstract|Introduction|Background|Related Work|"
        r"Methods?|Methodology|System Architecture|Experimental Setup|Implementation|"
        r"Results?|Evaluation|Discussion|Conclusion|References|Bibliography"
        r")):?\s*$",
        re.IGNORECASE | re.MULTILINE,
    )

    ROLE_KEYWORDS: Dict[str, List[str]] = {
        "abstract": ["abstract"],
        "intro": ["introduction", "background", "related work"],
        "methods": ["method", "methodology", "architecture", "experimental", "implementation"],
        "results": ["result", "evaluation", "discussion", "conclusion"],
        "references": ["reference", "bibliography"],
    }

    def infer_role(self, heading: str) -> str:
        """Maps a raw section heading to a canonical academic role."""
        h_lower = heading.lower()
        for role, keywords in self.ROLE_KEYWORDS.items():
            if any(kw in h_lower for kw in keywords):
                return role
        return "unknown"

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimates token count (~4 chars/token) for context-budget safety (NFR-02)."""
        return max(1, len(text) // 4)

    @staticmethod
    def _parse_references(ref_block: str) -> List[str]:
        """Extracts individual bibliography entries from the trailing References block."""
        lines = [line.strip() for line in ref_block.splitlines() if line.strip()]
        if not lines:
            return []

        entries: List[str] = []
        marker_pattern = re.compile(r"^(?:\[\d+\]|\d+\.)\s+")
        for line in lines:
            if marker_pattern.match(line) or not entries:
                entries.append(line)
            else:
                entries[-1] = f"{entries[-1]} {line}"
        return entries

    def segment(self, cleaned_text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Segments cleaned paper text into ordered section dicts and trailing references."""
        matches = list(self.HEADING_PATTERN.finditer(cleaned_text))
        if not matches:
            fallback = PaperSection(
                section_id="sec_01",
                original_heading="Body",
                inferred_role="unknown",
                raw_text=cleaned_text.strip(),
                estimated_tokens=self.estimate_tokens(cleaned_text),
                top_section_iso_ids=[],
            )
            return [asdict(fallback)], []

        sections: List[Dict[str, Any]] = []
        references: List[str] = []

        # Capture any leading text before the first explicit heading (e.g., title/preamble)
        preamble = cleaned_text[: matches[0].start()].strip()
        if preamble:
            sections.append(
                asdict(
                    PaperSection(
                        section_id="sec_01",
                        original_heading="Preamble",
                        inferred_role="unknown",
                        raw_text=preamble,
                        estimated_tokens=self.estimate_tokens(preamble),
                        top_section_iso_ids=[],
                    )
                )
            )

        for idx, match in enumerate(matches):
            heading = match.group(0).rstrip(":").strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_text)
            body = cleaned_text[start:end].strip()
            role = self.infer_role(heading)

            if role == "references":
                references.extend(self._parse_references(body))
                continue

            section = PaperSection(
                section_id=f"sec_{len(sections) + 1:02d}",
                original_heading=heading,
                inferred_role=role,
                raw_text=body,
                estimated_tokens=self.estimate_tokens(body),
                top_section_iso_ids=[],
            )
            sections.append(asdict(section))

        return sections, references


def segment_sections(cleaned_text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Module-level wrapper required by CI/CD unit tests."""
    return SectionSegmenter().segment(cleaned_text)