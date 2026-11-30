"""Post-assembly structural compliance linter and anti-hallucination critic (FR-11)."""

import re
from typing import Any, Dict, List, Set


class ComplianceLinter:
    """Audits assembled Markdown and Contract 2 JSON for ISO Directives Part 2 compliance."""

    MANDATORY_HEADINGS: List[str] = [
        "## Foreword",
        "## Introduction",
        "## 1 Scope",
        "## 2 Normative references",
        "## 3 Terms and definitions",
    ]

    NORMATIVE_VERB_PATTERN = re.compile(r"\b(?:shall|should|may)\b", re.IGNORECASE)
    BANNED_PRONOUN_PATTERN = re.compile(
        r"\b(?:we|our|ours|us|i|my|mine|this study|this paper|the authors)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _extract_valid_iso_ids(corpus: List[Dict[str, Any]]) -> Set[str]:
        """Extracts canonical ISO identifiers from config/iso_corpus.json."""
        return {
            entry["iso_id"].strip()
            for entry in corpus
            if isinstance(entry, dict) and entry.get("iso_id", "").strip()
        }

    @staticmethod
    def _normalize_iso_ref(ref: str) -> str:
        """Extracts the base ISO identifier from citations like 'ISO/IEC 25010:2023, Clause 4.2'."""
        return ref.split(",")[0].strip()

    def _check_mandatory_sections(self, markdown_text: str) -> List[str]:
        """Verifies all mandatory ISO Part 2 headings exist in exact sequential order."""
        missing: List[str] = []
        last_pos = -1

        for heading in self.MANDATORY_HEADINGS:
            pos = markdown_text.find(heading)
            if pos == -1:
                missing.append(heading)
            elif pos < last_pos:
                missing.append(f"{heading} (out of order)")
            else:
                last_pos = pos

        if "## 4 " not in markdown_text:
            missing.append("## 4 <Technical Clause>")

        return missing

    def _check_clauses_and_style(
        self, iso_clauses: Dict[str, Any], valid_iso_ids: Set[str]
    ) -> Dict[str, List[str]]:
        """Audits normative modal verbs, banned pronouns, and ISO citation grounding."""
        missing_verbs: List[str] = []
        pronoun_violations: List[str] = []
        hallucinated_refs: List[str] = []

        # 1. Check prose fields (scope, introduction) for banned first-person pronouns
        for field_name in ("scope", "introduction"):
            text = str(iso_clauses.get(field_name, ""))
            matches = self.BANNED_PRONOUN_PATTERN.findall(text)
            if matches:
                pronoun_violations.append(
                    f"{field_name}: found banned pronoun(s) {sorted(set(m.lower() for m in matches))}"
                )

        # 2. Check Clause 3 definitions for banned pronouns
        for term_entry in iso_clauses.get("terms_and_definitions", []):
            term = term_entry.get("term", "<unnamed>")
            definition = term_entry.get("definition", "")
            matches = self.BANNED_PRONOUN_PATTERN.findall(definition)
            if matches:
                pronoun_violations.append(
                    f"Term '{term}': found banned pronoun(s) {sorted(set(m.lower() for m in matches))}"
                )

        # 3. Check Normative References against valid corpus ISO IDs
        for norm_ref in iso_clauses.get("normative_references", []):
            raw_id = str(norm_ref.get("iso_id", "")).strip()
            base_id = self._normalize_iso_ref(raw_id)
            if raw_id and base_id not in valid_iso_ids and raw_id not in hallucinated_refs:
                hallucinated_refs.append(raw_id)

        # 4. Check Technical Clauses & Subclauses
        for c_idx, clause in enumerate(iso_clauses.get("technical_clauses", []), start=4):
            clause_title = clause.get("clause_title", f"Clause {c_idx}")
            grounded_ref = str(clause.get("grounded_iso_ref", "")).strip()

            if grounded_ref:
                base_ref = self._normalize_iso_ref(grounded_ref)
                if base_ref not in valid_iso_ids and grounded_ref not in hallucinated_refs:
                    hallucinated_refs.append(grounded_ref)

            for s_idx, sub in enumerate(clause.get("subclauses", []), start=1):
                sub_id = f"{c_idx}.{s_idx} ({sub.get('heading', clause_title)})"
                body = str(sub.get("body", ""))

                if not self.NORMATIVE_VERB_PATTERN.search(body):
                    missing_verbs.append(sub_id)

                pronoun_matches = self.BANNED_PRONOUN_PATTERN.findall(body)
                if pronoun_matches:
                    pronoun_violations.append(
                        f"{sub_id}: found banned pronoun(s) "
                        f"{sorted(set(m.lower() for m in pronoun_matches))}"
                    )

        return {
            "missing_normative_verb_clauses": missing_verbs,
            "banned_pronoun_violations": pronoun_violations,
            "hallucinated_iso_refs": hallucinated_refs,
        }

    def validate(
        self,
        markdown_text: str,
        iso_clauses: Dict[str, Any],
        corpus: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Runs deterministic compliance checks across structure, style, and ISO grounding."""
        valid_iso_ids = self._extract_valid_iso_ids(corpus)
        missing_sections = self._check_mandatory_sections(markdown_text)
        style_and_grounding = self._check_clauses_and_style(iso_clauses, valid_iso_ids)

        passed = (
            len(missing_sections) == 0
            and len(style_and_grounding["missing_normative_verb_clauses"]) == 0
            and len(style_and_grounding["banned_pronoun_violations"]) == 0
            and len(style_and_grounding["hallucinated_iso_refs"]) == 0
        )

        return {
            "passed": passed,
            "missing_mandatory_sections": missing_sections,
            "missing_normative_verb_clauses": style_and_grounding[
                "missing_normative_verb_clauses"
            ],
            "banned_pronoun_violations": style_and_grounding["banned_pronoun_violations"],
            "hallucinated_iso_refs": style_and_grounding["hallucinated_iso_refs"],
        }


def validate_iso_document(
    markdown_text: str, iso_clauses: Dict[str, Any], corpus: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Module-level wrapper required by CI/CD unit tests."""
    return ComplianceLinter().validate(markdown_text, iso_clauses, corpus)