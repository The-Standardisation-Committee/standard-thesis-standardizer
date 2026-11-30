"""Delimiter-isolated, few-shot, Chain-of-Thought prompt builders (FR-07, FR-08)."""

import json
from typing import Any, Dict, List, Optional


class PromptBuilder:
    """Constructs structured prompts enforcing ISO/IEC Directives Part 2 drafting rules."""

    START_DELIMITER = "<<<SOURCE_TEXT>>>"
    END_DELIMITER = "<<<END_SOURCE_TEXT>>>"

    DEFAULT_FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
        {
            "academic": "In our experiments, we aborted any worker thread whose latency exceeded 500 ms.",
            "iso_clause": "The processing pipeline shall terminate worker thread execution if latency exceeds 500 ms.",
            "modal_rule": "shall (mandatory requirement)",
        },
        {
            "academic": "We recommend caching repeated TF-IDF query vectors to reduce CPU overhead.",
            "iso_clause": "The retrieval engine should cache repeated TF-IDF query vectors to minimize computational overhead.",
            "modal_rule": "should (recommendation)",
        },
        {
            "academic": "Users are allowed to pass a custom top-k parameter via the command line.",
            "iso_clause": "The command-line interface may accept a user-configured top-k retrieval parameter.",
            "modal_rule": "may (permission)",
        },
        {
            "academic": "We normalized all document vectors to unit L2 length before computing similarity.",
            "iso_clause": "Document vectors shall be normalized to unit L2 norm prior to cosine similarity evaluation.",
            "modal_rule": "shall (impersonal passive normative form, zero first-person pronouns)",
        },
    ]

    def __init__(self, style_guide: Optional[Dict[str, Any]] = None) -> None:
        """Loads verbal-form rules, banned pronouns, and few-shot exemplars."""
        self.style_guide = style_guide or {}
        self.few_shot_examples = self.style_guide.get(
            "few_shot_examples", self.DEFAULT_FEW_SHOT_EXAMPLES
        )

    def wrap_untrusted_text(self, text: str) -> str:
        """Isolates raw paper prose inside explicit delimiters to prevent prompt injection."""
        return f"{self.START_DELIMITER}\n{text.strip()}\n{self.END_DELIMITER}"

    @staticmethod
    def _format_ranked_standards(ranked_standards: List[Dict[str, Any]]) -> str:
        """Formats retrieved ISO standards and clauses into a grounding reference block."""
        if not ranked_standards:
            return "No external ISO standards retrieved."

        lines: List[str] = []
        for std in ranked_standards:
            iso_id = std.get("iso_id", "UNKNOWN")
            title = std.get("title", "")
            score = std.get("similarity_score", 0.0)
            lines.append(f"- {iso_id}: {title} (cosine_similarity={score})")
            for clause in std.get("matched_clauses", []):
                c_id = clause.get("clause_id", "")
                c_head = clause.get("heading", "")
                c_sum = clause.get("summary", "")
                lines.append(f"    * Clause {c_id} ({c_head}): {c_sum}")
        return "\n".join(lines)

    def _format_few_shot_block(self) -> str:
        """Renders the 4 academic-to-ISO rewrite examples for consistent tone transfer."""
        blocks: List[str] = []
        for idx, ex in enumerate(self.few_shot_examples, start=1):
            blocks.append(
                f"Example {idx} [{ex.get('modal_rule', 'ISO style')}]:\n"
                f"  Academic: \"{ex.get('academic', '')}\"\n"
                f"  ISO Form: \"{ex.get('iso_clause', '')}\""
            )
        return "\n".join(blocks)

    def build_scope_intro_prompt(
        self, sections: List[Dict[str, Any]], ranked_standards: List[Dict[str, Any]]
    ) -> str:
        """Builds prompt mapping 'abstract' and 'intro' sections to Clause 1 (Scope) & Introduction."""
        selected = [
            s for s in sections if s.get("inferred_role") in {"abstract", "intro"}
        ] or sections[:1]

        combined_prose = "\n\n".join(
            f"[{s.get('original_heading', 'Section')}]\n{s.get('raw_text', '')}"
            for s in selected
        )
        delimited_source = self.wrap_untrusted_text(combined_prose)
        standards_block = self._format_ranked_standards(ranked_standards)

        return (
            "You are an ISO/IEC Directives Part 2 Technical Editor.\n"
            "Analyze the academic text delimited below and draft:\n"
            "1. 'scope': A concise Clause 1 Scope statement defining what this specification covers "
            "(begin with 'This document specifies...').\n"
            "2. 'introduction': Informative background context explaining the problem and motivation.\n\n"
            "STRICT RULES:\n"
            "- Use third-person, impersonal formal style.\n"
            "- NEVER use first-person pronouns ('we', 'our', 'us', 'I', 'my', 'this study', 'this paper').\n"
            "- Do NOT invent unsupported specifications or fake ISO numbers.\n\n"
            f"RETRIEVED ISO CONTEXT:\n{standards_block}\n\n"
            f"SOURCE ACADEMIC TEXT:\n{delimited_source}\n\n"
            "Return ONLY a valid JSON object with exact keys:\n"
            '{"scope": "...", "introduction": "..."}'
        )

    def build_terms_prompt(self, sections: List[Dict[str, Any]]) -> str:
        """Builds prompt extracting 5-10 non-circular domain definitions for Clause 3."""
        combined_prose = "\n\n".join(s.get("raw_text", "") for s in sections if s.get("raw_text"))
        delimited_source = self.wrap_untrusted_text(combined_prose)

        return (
            "You are an ISO/IEC Directives Part 2 Terminology Specialist.\n"
            "Extract 5 to 10 key technical terms from the delimited academic text and write formal "
            "ISO Clause 3 definitions.\n\n"
            "STRICT ISO TERMINOLOGY RULES:\n"
            "- Each definition must be a single descriptive phrase (NOT a full sentence with a period).\n"
            "- Start definitions with a lowercase letter (unless a proper noun).\n"
            "- Avoid circular definitions (do not repeat the term itself inside its definition).\n"
            "- NEVER use first-person pronouns ('we', 'our', 'this study', 'this paper').\n\n"
            f"SOURCE ACADEMIC TEXT:\n{delimited_source}\n\n"
            "Return ONLY a valid JSON object with exact schema:\n"
            '{"terms_and_definitions": [{"term": "...", "definition": "..."}]}'
        )

    def build_clause_prompt(
        self, section: Dict[str, Any], ranked_standards: List[Dict[str, Any]]
    ) -> str:
        """Builds CoT + few-shot prompt transforming technical prose into normative clauses."""
        heading = section.get("original_heading", "Technical Section")
        raw_text = section.get("raw_text", "")
        delimited_source = self.wrap_untrusted_text(f"{heading}\n\n{raw_text}")
        standards_block = self._format_ranked_standards(ranked_standards)
        few_shot_block = self._format_few_shot_block()

        return (
            "You are an ISO/IEC Directives Part 2 Standards Architect.\n"
            "Transform the academic section delimited below into normative ISO technical clauses.\n\n"
            "STEP-BY-STEP CHAIN-OF-THOUGHT INSTRUCTIONS:\n"
            "Step 1: Identify concrete engineering mechanisms, thresholds, and behaviors in the delimited text.\n"
            "Step 2: Map each claim to the most relevant retrieved ISO standard and clause listed below.\n"
            "Step 3: Rewrite each claim into an objective, verifiable normative requirement.\n"
            "You MUST record your step-by-step analysis in the 'reasoning_trace' field BEFORE generating "
            "'technical_clauses'.\n\n"
            "MANDATORY ISO STYLE CONSTRAINTS:\n"
            "1. Every subclause 'body' MUST include an explicit ISO modal verb: "
            "'shall' (requirement), 'should' (recommendation), or 'may' (permission).\n"
            "2. ZERO first-person pronouns ('we', 'our', 'ours', 'us', 'I', 'my', 'this study', 'this paper').\n"
            "3. 'grounded_iso_ref' MUST ONLY cite an exact ISO identifier from the RETRIEVED ISO STANDARDS "
            "list below. Never fabricate ISO identifiers.\n"
            "4. Preserve exact numeric thresholds from the source text; do not invent arbitrary numbers.\n\n"
            f"FEW-SHOT STYLE EXAMPLES:\n{few_shot_block}\n\n"
            f"RETRIEVED ISO STANDARDS (ALLOWED CITATIONS):\n{standards_block}\n\n"
            f"SOURCE ACADEMIC SECTION:\n{delimited_source}\n\n"
            "Return ONLY a valid JSON object matching this exact schema:\n"
            "{\n"
            '  "reasoning_trace": "Step 1: ... Step 2: ... Step 3: ...",\n'
            '  "technical_clauses": [\n'
            "    {\n"
            '      "clause_title": "...",\n'
            '      "grounded_iso_ref": "ISO/IEC XXXXX:YYYY, Clause Z.Z",\n'
            '      "subclauses": [\n'
            "        {\n"
            '          "heading": "...",\n'
            '          "body": "..."\n'
            "        }\n"
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}"
        )

    def build_reflection_prompt(
        self,
        draft_clauses: Dict[str, Any],
        violations: List[str],
        ranked_standards: List[Dict[str, Any]],
    ) -> str:
        """Builds self-reflection repair prompt listing specific critic violations (FR-09)."""
        standards_block = self._format_ranked_standards(ranked_standards)
        violations_block = "\n".join(f"- {v}" for v in violations)
        draft_json = json.dumps(draft_clauses, indent=2, ensure_ascii=False)

        return (
            "You are an ISO/IEC Directives Part 2 Quality Assurance Critic.\n"
            "The draft ISO specification JSON below failed automated compliance checks.\n"
            "Repair EVERY listed violation while preserving all compliant clauses and technical facts.\n\n"
            f"DETECTED COMPLIANCE VIOLATIONS TO FIX:\n{violations_block}\n\n"
            f"ALLOWED RETRIEVED ISO STANDARDS:\n{standards_block}\n\n"
            "REPAIR RULES:\n"
            "1. Ensure every subclause 'body' contains 'shall', 'should', or 'may'.\n"
            "2. Remove all first-person pronouns ('we', 'our', 'this study', 'this paper').\n"
            "3. Replace any invalid 'grounded_iso_ref' or 'normative_references' entry with an exact "
            "ISO ID from ALLOWED RETRIEVED ISO STANDARDS above.\n\n"
            f"DRAFT JSON TO REPAIR:\n{draft_json}\n\n"
            "Return ONLY the corrected complete JSON object with keys: "
            "'reasoning_trace', 'scope', 'introduction', 'normative_references', "
            "'terms_and_definitions', and 'technical_clauses'."
        )


def build_clause_prompt(
    section: Dict[str, Any], ranked_standards: List[Dict[str, Any]]
) -> str:
    """Module-level wrapper required by CI/CD unit tests."""
    return PromptBuilder().build_clause_prompt(section, ranked_standards)