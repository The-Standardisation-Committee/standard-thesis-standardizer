# tests/test_output_validator.py
import json
from pathlib import Path
from output.assembler import assemble_markdown
from output.validator import validate_iso_document


def test_assembler_and_validator_pass_on_valid_contract():
    parsed = json.loads(Path("tests/fixtures/mock_parsed_paper.json").read_text(encoding="utf-8"))
    clauses = json.loads(Path("tests/fixtures/mock_iso_clauses.json").read_text(encoding="utf-8"))
    corpus = json.loads(Path("config/iso_corpus.json").read_text(encoding="utf-8"))

    md_output = assemble_markdown(parsed, clauses)
    report = validate_iso_document(md_output, clauses, corpus)

    assert report["passed"] is True
    assert report["missing_mandatory_sections"] == []
    assert report["banned_pronoun_violations"] == []
    assert report["hallucinated_iso_refs"] == []


def test_validator_catches_first_person_pronouns_and_hallucinated_iso():
    corpus = json.loads(Path("config/iso_corpus.json").read_text(encoding="utf-8"))
    bad_clauses = {
        "reasoning_trace": "Test trace",
        "scope": "Scope text.",
        "introduction": "Intro text.",
        "normative_references": [],
        "terms_and_definitions": [],
        "technical_clauses": [{
            "clause_title": "Bad Clause",
            "grounded_iso_ref": "ISO/FAKE 999999:2099",
            "subclauses": [{
                "heading": "Bad Subclause",
                "body": "In this study, we recommend setting latency below 500 ms."
            }]
        }]
    }
    report = validate_iso_document("# Fake Doc", bad_clauses, corpus)
    assert report["passed"] is False
    assert len(report["banned_pronoun_violations"]) > 0
    assert "ISO/FAKE 999999:2099" in report["hallucinated_iso_refs"]