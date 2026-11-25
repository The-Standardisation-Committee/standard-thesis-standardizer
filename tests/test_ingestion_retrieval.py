# tests/test_ingestion_retrieval.py
import json
from pathlib import Path
from ingestion.sanitizer import sanitize_text
from ingestion.segmenter import segment_sections
from ingestion.retriever import rank_iso_standards


def test_sanitizer_removes_copy_paste_artifacts():
    raw = "This is a hyphen-\nated word with ﬁgures and stray page\n\n42\n\nnumbers."
    cleaned = sanitize_text(raw)
    assert "hyphenated" in cleaned
    assert "figures" in cleaned
    assert "\n42\n" not in cleaned


def test_segmenter_extracts_roles_and_references():
    raw = (
        "Abstract\nWe propose a low-latency pipeline.\n\n"
        "1. Introduction\nLatency matters.\n\n"
        "2. Methodology\nThe system processes packets in 10 ms.\n\n"
        "References\n[1] Smith, J. (2025). Packet Timing. IEEE."
    )
    sections, refs = segment_sections(raw)
    roles = [s["inferred_role"] for s in sections]
    assert roles == ["abstract", "intro", "methods"]
    assert len(refs) == 1
    assert "[1]" in refs[0]


def test_retriever_ranks_relevant_iso_standards_with_cosine_similarity():
    corpus = json.loads(Path("config/iso_corpus.json").read_text(encoding="utf-8"))
    sections = [{
        "section_id": "sec_01",
        "inferred_role": "methods",
        "raw_text": "Software response time, throughput efficiency, and system compatibility metrics."
    }]
    ranked = rank_iso_standards(sections, corpus, top_k=2)
    assert len(ranked) == 2
    assert 0.0 <= ranked[1]["similarity_score"] <= ranked[0]["similarity_score"] <= 1.0