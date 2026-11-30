import re
from .contracts import Draft, Paper
from .llm_client import GemmaClient
from .prompts import GUIDE, build_clause_prompt

ISO_ID = re.compile(r"\bISO(?:/[A-Z]+)*\s+\d+(?:-\d+)*(?::\d{4})?", re.I)


def words(values):
    return re.compile(r"\b(?:" + "|".join(map(re.escape, values)) + r")\b", re.I)


MODAL = words([form[key] for form in GUIDE["verbal_forms"].values() for key in ("preferred", "negative")])
BANNED = words(GUIDE["banned_first_person_pronouns"])


def compliant(body):
    return bool(MODAL.search(body)) and not BANNED.search(body)


def audit(draft, standards):
    allowed = {s["iso_id"] for s in standards}
    refs = allowed | {f"{s['iso_id']}, Clause {c['clause_id']}" for s in standards for c in s["matched_clauses"]}
    errors = []
    for ref in draft.normative_references:
        if ref.iso_id not in allowed:
            errors.append(f"Unknown normative reference {ref.iso_id}")
    if set(ISO_ID.findall(draft.model_dump_json())) - allowed:
        errors.append("Remove ISO IDs absent from the retrieved references")
    for clause in draft.technical_clauses:
        if clause.grounded_iso_ref not in refs:
            errors.append(f"Unknown grounding for {clause.clause_title}")
        for sub in clause.subclauses:
            if not compliant(sub.body):
                errors.append(f"{sub.heading}: check modal and banned first-person expressions")
    return errors


def chunks(section, standards, client, enhanced):
    def fits(text):
        prompt = build_clause_prompt(dict(section, raw_text=text), standards, enhanced=enhanced)
        return len(prompt.encode()) + 128 + (512 if enhanced else 0) <= client.max_context_tokens * 0.7

    buffer = ""
    for paragraph in re.split(r"\n\s*\n", section["raw_text"].strip()):
        joined = (buffer + "\n\n" + paragraph).strip()
        if fits(joined):
            buffer = joined
        else:
            if not fits(paragraph):
                raise ValueError("One paragraph and its references exceed the context budget")
            if buffer:
                yield dict(section, raw_text=buffer)
            buffer = paragraph
    if buffer:
        yield dict(section, raw_text=buffer)


def transform_paper_to_iso(parsed_paper, llm_client=None, *, enhanced=True):
    paper = Paper.model_validate(parsed_paper)
    client = llm_client if llm_client is not None else GemmaClient()
    standards = {s.iso_id: s.model_dump() for s in paper.ranked_standards}
    merged = Draft(reasoning_trace="", scope="", introduction="", normative_references=[],
                   terms_and_definitions=[], technical_clauses=[]).model_dump()
    for section in paper.sections:
        if section.inferred_role == "references":
            continue
        selected = [standards[i] for i in section.top_section_iso_ids if i in standards]
        selected = selected[:3] if enhanced else []
        # Include one leading match per standard before taking extra clauses.
        limited = [dict(s, matched_clauses=[]) for s in selected]
        slots = 3
        for depth in range(3):
            for original, limited_ref in zip(selected, limited):
                if slots and len(original["matched_clauses"]) > depth:
                    limited_ref["matched_clauses"].append(original["matched_clauses"][depth])
                    slots -= 1
        selected = limited
        for chunk in chunks(section.model_dump(), selected, client, enhanced):
            feedback = ""
            attempts = 3 if enhanced else 1
            for attempt in range(attempts):
                prompt = build_clause_prompt(chunk, selected, enhanced=enhanced, feedback=feedback)
                try:
                    draft = Draft.model_validate(client.generate_json(prompt))
                    errors = audit(draft, selected) if enhanced else []
                    if errors:
                        raise ValueError("; ".join(errors))
                    break
                except ValueError as exc:
                    if attempt + 1 == attempts:
                        raise ValueError(f"{section.section_id}: {exc}") from exc
                    feedback = str(exc).encode()[:220].decode(errors="ignore")
            for key, value in draft.model_dump().items():
                if isinstance(value, list):
                    for entry in value:
                        if entry not in merged[key]:
                            merged[key].append(entry)
                elif value and value not in merged[key].split("\n\n"):
                    merged[key] = (merged[key] + "\n\n" + value).strip()
    return merged
