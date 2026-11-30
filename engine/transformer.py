"""Multi-pass Gemma orchestration and Agentic Reflexion repair loop (FR-08, FR-09)."""

import re
from typing import Any, Dict, List, Optional, Set
from engine.prompts import PromptBuilder


class NormativeTransformer:
    """Orchestrates Contract 1 -> Contract 2 transformation with two-pass Reflexion repair."""

    NORMATIVE_VERB_PATTERN = re.compile(r"\b(?:shall|should|may)\b", re.IGNORECASE)
    BANNED_PRONOUN_PATTERN = re.compile(
        r"\b(?:we|our|ours|us|i|my|mine|this study|this paper|the authors)\b",
        re.IGNORECASE,
    )

    SYSTEM_INSTRUCTION = (
        "You are an automated ISO/IEC Directives Part 2 standardization engine. "
        "Always output strictly valid JSON conforming to the requested schema."
    )

    def __init__(
        self,
        llm_client: Any,
        prompt_builder: Optional[PromptBuilder] = None,
        max_reflection_rounds: int = 2,
    ) -> None:
        self.llm_client = llm_client
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.max_reflection_rounds = max_reflection_rounds

    @staticmethod
    def _extract_valid_iso_ids(ranked_standards: List[Dict[str, Any]]) -> Set[str]:
        """Extracts canonical ISO identifiers from Contract 1 ranked_standards."""
        return {
            str(std.get("iso_id", "")).strip()
            for std in ranked_standards
            if str(std.get("iso_id", "")).strip()
        }

    @staticmethod
    def _normalize_iso_ref(ref: str) -> str:
        """Extracts the base ISO identifier from citations like 'ISO/IEC 25010:2023, Clause 4.2'."""
        return ref.split(",")[0].strip()

    def audit_draft(self, draft: Dict[str, Any], valid_iso_ids: Set[str]) -> List[str]:
        """Critiques generated Contract 2 JSON against ISO compliance rules (FR-09)."""
        violations: List[str] = []

        # 1. Check scope and introduction for banned first-person pronouns
        for field_name in ("scope", "introduction"):
            text = str(draft.get(field_name, ""))
            matches = self.BANNED_PRONOUN_PATTERN.findall(text)
            if matches:
                violations.append(
                    f"{field_name} contains banned pronoun(s): {sorted(set(m.lower() for m in matches))}"
                )

        # 2. Check Clause 3 terms for banned first-person pronouns
        for term_entry in draft.get("terms_and_definitions", []):
            term = term_entry.get("term", "<unnamed>")
            definition = str(term_entry.get("definition", ""))
            matches = self.BANNED_PRONOUN_PATTERN.findall(definition)
            if matches:
                violations.append(
                    f"Term '{term}' contains banned pronoun(s): {sorted(set(m.lower() for m in matches))}"
                )

        # 3. Check normative_references against valid retrieved ISO IDs
        if valid_iso_ids:
            for ref in draft.get("normative_references", []):
                raw_id = str(ref.get("iso_id", "")).strip()
                base_id = self._normalize_iso_ref(raw_id)
                if raw_id and base_id not in valid_iso_ids:
                    violations.append(
                        f"Ungrounded normative reference '{raw_id}' not in retrieved standards {sorted(valid_iso_ids)}"
                    )

        # 4. Check technical_clauses & subclauses for modals, banned pronouns, and valid ISO refs
        for c_idx, clause in enumerate(draft.get("technical_clauses", []), start=1):
            c_title = clause.get("clause_title", f"Clause {c_idx}")
            grounded_ref = str(clause.get("grounded_iso_ref", "")).strip()

            if valid_iso_ids and grounded_ref:
                base_ref = self._normalize_iso_ref(grounded_ref)
                if base_ref not in valid_iso_ids:
                    violations.append(
                        f"Clause '{c_title}' cites ungrounded ISO ref '{grounded_ref}'"
                    )

            for s_idx, sub in enumerate(clause.get("subclauses", []), start=1):
                s_head = sub.get("heading", f"Subclause {c_idx}.{s_idx}")
                body = str(sub.get("body", ""))

                if not self.NORMATIVE_VERB_PATTERN.search(body):
                    violations.append(
                        f"Subclause '{s_head}' lacks a mandatory ISO modal verb ('shall', 'should', or 'may')"
                    )

                pronoun_matches = self.BANNED_PRONOUN_PATTERN.findall(body)
                if pronoun_matches:
                    violations.append(
                        f"Subclause '{s_head}' contains banned pronoun(s): "
                        f"{sorted(set(m.lower() for m in pronoun_matches))}"
                    )

        return violations

    def reflect_and_repair(
        self,
        draft: Dict[str, Any],
        violations: List[str],
        ranked_standards: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Executes targeted regeneration using PromptBuilder.build_reflection_prompt()."""
        reflection_prompt = self.prompt_builder.build_reflection_prompt(
            draft_clauses=draft,
            violations=violations,
            ranked_standards=ranked_standards,
        )
        repaired = self.llm_client.generate_json(
            reflection_prompt, system_instruction=self.SYSTEM_INSTRUCTION
        )

        # Merge repaired fields safely while preserving any keys omitted by the model
        merged = dict(draft)
        for key in (
            "reasoning_trace",
            "scope",
            "introduction",
            "normative_references",
            "terms_and_definitions",
            "technical_clauses",
        ):
            if key in repaired and repaired[key]:
                merged[key] = repaired[key]
        return merged

    def _prepare_section_chunks(self, section: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Splits oversized sections into budget-safe sub-sections when token budget is exceeded."""
        raw_text = section.get("raw_text", "")
        if not hasattr(self.llm_client, "sub_chunk_text"):
            return [section]

        # Reserve ~45% of prompt budget for system instructions, few-shot examples & ISO context
        max_section_tokens = 2500
        if hasattr(self.llm_client, "max_prompt_tokens"):
            max_section_tokens = max(500, int(self.llm_client.max_prompt_tokens * 0.55))

        chunks = self.llm_client.sub_chunk_text(raw_text, max_tokens=max_section_tokens)
        if len(chunks) <= 1:
            return [section]

        sub_sections: List[Dict[str, Any]] = []
        for idx, chunk_text in enumerate(chunks, start=1):
            sub_sec = dict(section)
            sub_sec["section_id"] = f"{section.get('section_id', 'sec')}_part{idx}"
            sub_sec["original_heading"] = f"{section.get('original_heading', 'Section')} (Part {idx})"
            sub_sec["raw_text"] = chunk_text
            sub_sections.append(sub_sec)
        return sub_sections

    def transform(self, parsed_paper: Dict[str, Any]) -> Dict[str, Any]:
        """Executes end-to-end Contract 1 -> Contract 2 transformation with Reflexion loop."""
        sections: List[Dict[str, Any]] = parsed_paper.get("sections", [])
        ranked_standards: List[Dict[str, Any]] = parsed_paper.get("ranked_standards", [])
        valid_iso_ids = self._extract_valid_iso_ids(ranked_standards)

        # Pass 1: Scope (Clause 1) & Introduction
        scope_prompt = self.prompt_builder.build_scope_intro_prompt(sections, ranked_standards)
        scope_resp = self.llm_client.generate_json(
            scope_prompt, system_instruction=self.SYSTEM_INSTRUCTION
        )
        scope_text = str(scope_resp.get("scope", "This document specifies technical requirements."))
        intro_text = str(scope_resp.get("introduction", "Background context."))

        # Pass 2: Clause 3 Terms and Definitions
        terms_prompt = self.prompt_builder.build_terms_prompt(sections)
        terms_resp = self.llm_client.generate_json(
            terms_prompt, system_instruction=self.SYSTEM_INSTRUCTION
        )
        terms_list = terms_resp.get("terms_and_definitions", [])

        # Pass 3: Chain-of-Thought Normative Technical Clauses across body sections
        body_sections = [
            s for s in sections if s.get("inferred_role") not in {"abstract", "intro", "references"}
        ] or sections

        reasoning_steps: List[str] = []
        technical_clauses: List[Dict[str, Any]] = []

        for section in body_sections:
            for chunk_sec in self._prepare_section_chunks(section):
                clause_prompt = self.prompt_builder.build_clause_prompt(
                    chunk_sec, ranked_standards
                )
                clause_resp = self.llm_client.generate_json(
                    clause_prompt, system_instruction=self.SYSTEM_INSTRUCTION
                )
                trace = str(clause_resp.get("reasoning_trace", "")).strip()
                if trace:
                    reasoning_steps.append(f"[{chunk_sec.get('section_id', 'sec')}] {trace}")

                generated_clauses = clause_resp.get("technical_clauses", [])
                if isinstance(generated_clauses, list):
                    technical_clauses.extend(generated_clauses)

        normative_refs = [
            {"iso_id": std["iso_id"], "title": std.get("title", "")}
            for std in ranked_standards
            if std.get("iso_id")
        ]

        draft: Dict[str, Any] = {
            "reasoning_trace": "\n".join(reasoning_steps).strip()
            or "Step 1: Analyzed source sections. Step 2: Mapped to retrieved ISO standards.",
            "scope": scope_text,
            "introduction": intro_text,
            "normative_references": normative_refs,
            "terms_and_definitions": terms_list if isinstance(terms_list, list) else [],
            "technical_clauses": technical_clauses,
        }

        # Pass 4: Agentic Reflexion self-critique and repair loop (FR-09)
        for _ in range(self.max_reflection_rounds):
            violations = self.audit_draft(draft, valid_iso_ids)
            if not violations:
                break
            draft = self.reflect_and_repair(draft, violations, ranked_standards)

        return draft


def transform_paper_to_iso(parsed_paper: Dict[str, Any], llm_client: Any) -> Dict[str, Any]:
    """Module-level wrapper required by CI/CD unit tests."""
    return NormativeTransformer(llm_client=llm_client).transform(parsed_paper)