"""Deterministic ISO/IEC Directives Part 2 Markdown skeleton assembler (FR-10)."""

from pathlib import Path
from typing import Any, Dict, List


class ISOAssembler:
    """Injects Contract 2 JSON fields into config/iso_template.md in exact ISO order."""

    DEFAULT_TEMPLATE = (
        "# {{doc_id}} — {{title}}\n\n"
        "## Foreword\n"
        "This document was generated in accordance with ISO/IEC Directives, Part 2 "
        "structural conventions.\n\n"
        "## Introduction\n"
        "{{introduction}}\n\n"
        "## 1 Scope\n"
        "{{scope}}\n\n"
        "## 2 Normative references\n"
        "{{normative_references}}\n\n"
        "## 3 Terms and definitions\n"
        "For the purposes of this document, the following terms and definitions apply.\n\n"
        "{{terms_and_definitions}}\n\n"
        "{{technical_clauses}}\n"
    )

    def __init__(self, template_path: str = "config/iso_template.md") -> None:
        self.template_path = Path(template_path)

    def _load_template(self) -> str:
        """Loads the ISO/IEC Directives Part 2 Markdown skeleton from disk."""
        if self.template_path.exists():
            return self.template_path.read_text(encoding="utf-8")
        return self.DEFAULT_TEMPLATE

    @staticmethod
    def _format_normative_references(
        normative_refs: List[Dict[str, str]], bibliography: List[str]
    ) -> str:
        """Formats Clause 2 combining retrieved ISO standards and paper bibliography."""
        lines: List[str] = []

        for ref in normative_refs:
            iso_id = ref.get("iso_id", "").strip()
            title = ref.get("title", "").strip()
            if iso_id and title:
                lines.append(f"- **{iso_id}**, *{title}*")
            elif iso_id:
                lines.append(f"- **{iso_id}**")

        for entry in bibliography:
            cleaned_entry = entry.strip()
            if cleaned_entry:
                lines.append(f"- {cleaned_entry}")

        if not lines:
            return "There are no normative references in this document."

        intro = (
            "The following documents are referred to in the text in such a way that "
            "some or all of their content constitutes requirements of this document.\n"
        )
        return intro + "\n".join(lines)

    @staticmethod
    def _format_terms(terms: List[Dict[str, str]]) -> str:
        """Alphabetizes Clause 3 entries and numbers them 3.1, 3.2, 3.3..."""
        valid_terms = [
            t for t in terms if t.get("term", "").strip() and t.get("definition", "").strip()
        ]
        if not valid_terms:
            return "No terms and definitions are listed in this document."

        sorted_terms = sorted(valid_terms, key=lambda item: item["term"].strip().lower())
        blocks: List[str] = []
        for idx, item in enumerate(sorted_terms, start=1):
            term = item["term"].strip()
            definition = item["definition"].strip()
            blocks.append(f"### 3.{idx} {term}\n{definition}")

        return "\n\n".join(blocks)

    @staticmethod
    def _format_technical_clauses(clauses: List[Dict[str, Any]]) -> str:
        """Renders Clauses 4, 4.1, 4.2... with grounded ISO reference citations."""
        if not clauses:
            return "## 4 Requirements\nNo technical requirements specified."

        rendered_clauses: List[str] = []
        for clause_num, clause in enumerate(clauses, start=4):
            title = clause.get("clause_title", f"Technical Requirements {clause_num - 3}").strip()
            grounded_ref = clause.get("grounded_iso_ref", "").strip()

            section_lines: List[str] = [f"## {clause_num} {title}"]
            if grounded_ref:
                section_lines.append(f"> *Grounded Reference: {grounded_ref}*")

            subclauses = clause.get("subclauses", [])
            for sub_num, sub in enumerate(subclauses, start=1):
                sub_heading = sub.get("heading", f"Requirement {sub_num}").strip()
                sub_body = sub.get("body", "").strip()
                section_lines.append(f"\n### {clause_num}.{sub_num} {sub_heading}\n{sub_body}")

            rendered_clauses.append("\n".join(section_lines))

        return "\n\n".join(rendered_clauses)

    def assemble(self, parsed_paper: Dict[str, Any], iso_clauses: Dict[str, Any]) -> str:
        """Populates iso_template.md placeholders to produce the final ISO Markdown document."""
        template = self._load_template()
        metadata = parsed_paper.get("metadata", {})

        doc_id = str(metadata.get("doc_id", "ISO/WD 2026-01")).strip()
        title = str(metadata.get("title", "Untitled Standard")).strip()
        introduction = str(iso_clauses.get("introduction", "")).strip() or "No introduction provided."
        scope = str(iso_clauses.get("scope", "")).strip() or "No scope provided."

        normative_refs_md = self._format_normative_references(
            iso_clauses.get("normative_references", []),
            parsed_paper.get("references", []),
        )
        terms_md = self._format_terms(iso_clauses.get("terms_and_definitions", []))
        technical_clauses_md = self._format_technical_clauses(
            iso_clauses.get("technical_clauses", [])
        )

        rendered = (
            template.replace("{{doc_id}}", doc_id)
            .replace("{{title}}", title)
            .replace("{{introduction}}", introduction)
            .replace("{{scope}}", scope)
            .replace("{{normative_references}}", normative_refs_md)
            .replace("{{terms_and_definitions}}", terms_md)
            .replace("{{technical_clauses}}", technical_clauses_md)
        )
        return rendered.strip() + "\n"


def assemble_markdown(parsed_paper: Dict[str, Any], iso_clauses: Dict[str, Any]) -> str:
    """Module-level wrapper required by CI/CD unit tests."""
    return ISOAssembler().assemble(parsed_paper, iso_clauses)