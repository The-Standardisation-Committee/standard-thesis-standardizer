"""End-to-end empirical benchmark script for presentation metrics (gemma4:31b)."""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from engine.llm_client import GemmaClient, GemmaConfig
from engine.prompts import PromptBuilder
from engine.transformer import NormativeTransformer
from ingestion.retriever import ISORetriever
from ingestion.sanitizer import TextSanitizer
from ingestion.segmenter import SectionSegmenter
from output.assembler import ISOAssembler
from output.validator import ComplianceLinter

OLLAMA_URL = "http://163.143.132.112:11434/api/chat"
MODEL_NAME = "gemma4:31b"

# 5 arXiv-style abstracts + sample_paper.txt (6 papers total)
ARXIV_SAMPLES: List[Dict[str, Any]] = [
    {
        "id": "arxiv_2401_latency",
        "title": "Sub-50ms Stream Processing Under Tail-Latency Constraints",
        "relevant_iso_ids": ["ISO/IEC 25010:2023"],
        "expected_sections": [
            {"heading": "Abstract", "role": "abstract"},
            {"heading": "1. Methodology", "role": "methods"},
        ],
        "raw_text": (
            "Abstract\n"
            "In this paper, we present a bounded-queue stream engine designed for strict tail-latency "
            "guarantees. Our system monitors p99 response time and throughput across distributed worker "
            "nodes to prevent cascading overload.\n\n"
            "1. Methodology\n"
            "We enforce a hard 50 ms execution timeout on all incoming RPC requests and automatically "
            "fail over unresponsive partitions within 200 ms to maintain 99.99% service availability."
        ),
    },
    {
        "id": "arxiv_2403_zerotrust",
        "title": "Cryptographic Key Rotation and Role-Based Access Auditing in Multi-Tenant Clouds",
        "relevant_iso_ids": ["ISO/IEC 27001:2022"],
        "expected_sections": [
            {"heading": "Abstract", "role": "abstract"},
            {"heading": "1. Architecture", "role": "methods"},
        ],
        "raw_text": (
            "Abstract\n"
            "We propose an automated information security framework for multi-tenant cloud storage. "
            "Our study addresses unauthorized privilege escalation, encryption at rest, and periodic "
            "cryptographic risk assessments.\n\n"
            "1. Architecture\n"
            "We rotate AES-256-GCM data encryption keys every 30 days and require hardware-backed "
            "multi-factor authentication before granting administrative access to audit logs."
        ),
    },
    {
        "id": "arxiv_2405_llm_eval",
        "title": "Mitigating Hallucination and Dataset Bias in Regulated Clinical Language Models",
        "relevant_iso_ids": ["ISO/IEC 42001:2023", "ISO/IEC 25010:2023"],
        "expected_sections": [
            {"heading": "Abstract", "role": "abstract"},
            {"heading": "1. Evaluation", "role": "results"},
        ],
        "raw_text": (
            "Abstract\n"
            "We investigate algorithmic bias, model transparency, and factual hallucination risks when "
            "deploying large language models in safety-critical domains. Our governance pipeline logs "
            "training dataset lineage and out-of-distribution confidence bounds.\n\n"
            "1. Evaluation\n"
            "We validate every model checkpoint against a held-out benchmark dataset and block deployment "
            "whenever factual hallucination exceeds 1.5% or demographic parity diverges beyond 0.05."
        ),
    },
    {
        "id": "arxiv_2407_timestamps",
        "title": "Deterministic UTC Event Ordering Across Geo-Replicated Telemetry Pipelines",
        "relevant_iso_ids": ["ISO 8601-1:2019", "ISO/IEC 25010:2023"],
        "expected_sections": [
            {"heading": "Abstract", "role": "abstract"},
            {"heading": "1. Implementation", "role": "methods"},
        ],
        "raw_text": (
            "Abstract\n"
            "In our work, we eliminate clock-skew anomalies in cross-region telemetry ingestion by "
            "enforcing canonical Gregorian calendar date and 24-hour UTC timestamp representations.\n\n"
            "1. Implementation\n"
            "We serialize all event timestamps in extended UTC format (YYYY-MM-DDTHH:MM:SSZ) with "
            "millisecond precision and reject local timezone offsets lacking explicit UTC designators."
        ),
    },
    {
        "id": "arxiv_2409_qa_traceability",
        "title": "Automated Artifact Traceability and Release Verification in Continuous Manufacturing",
        "relevant_iso_ids": ["ISO 9001:2015"],
        "expected_sections": [
            {"heading": "Abstract", "role": "abstract"},
            {"heading": "1. Results", "role": "results"},
        ],
        "raw_text": (
            "Abstract\n"
            "We describe a quality management workflow that tracks calibration records, supplier lot "
            "traceability, and post-delivery non-conformance audits across assembly lines.\n\n"
            "1. Results\n"
            "Our workflow records immutable inspection checksums prior to product release and triggers "
            "mandatory root-cause corrective actions whenever defect rates exceed 0.2%."
        ),
    },
]


def precision_at_k(retrieved: List[str], relevant: Set[str], k: int = 3) -> float:
    return sum(1 for x in retrieved[:k] if x in relevant) / k if k > 0 else 0.0


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int = 3) -> float:
    return sum(1 for x in retrieved[:k] if x in relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int = 3) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(retrieved[:k]) if x in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def count_subclauses(iso_clauses: Dict[str, Any]) -> int:
    return sum(len(c.get("subclauses", [])) for c in iso_clauses.get("technical_clauses", []))


def main() -> None:
    corpus = json.loads(Path("config/iso_corpus.json").read_text(encoding="utf-8"))
    style_guide_path = Path("config/iso_style_guide.json")
    style_guide = json.loads(style_guide_path.read_text(encoding="utf-8")) if style_guide_path.exists() else {}

    # Build full 6-paper dataset (sample_paper.txt + 5 arXiv abstracts)
    dataset = list(ARXIV_SAMPLES)
    sample_fixture = Path("tests/fixtures/sample_paper.txt")
    if sample_fixture.exists():
        dataset.insert(
            0,
            {
                "id": "fixture_sample_paper",
                "title": "Sample Research Paper Fixture",
                "relevant_iso_ids": ["ISO/IEC 25010:2023"],
                "expected_sections": None,  # Auto-skip boundary F1 if ground-truth headings unknown
                "raw_text": sample_fixture.read_text(encoding="utf-8"),
            },
        )

    sanitizer = TextSanitizer()
    segmenter = SectionSegmenter()
    retriever = ISORetriever(corpus)
    assembler = ISOAssembler()
    linter = ComplianceLinter()

    client = GemmaClient(
        GemmaConfig(
            model_name=MODEL_NAME,
            temperature=0.2,
            max_context_tokens=16384,
            backend="ollama",
            ollama_url=OLLAMA_URL,
            timeout_sec=180,
        )
    )
    prompt_builder = PromptBuilder(style_guide=style_guide)

    # Metric accumulators
    ing_latencies: List[float] = []
    tp = fp = fn = 0
    p_scores, r_scores, ndcg_scores = [], [], []

    zs_total_subs = zs_compliant_subs = zs_hallucinated_refs = 0
    full_total_subs = full_compliant_subs = full_hallucinated_refs = 0
    v_initial_total = v_final_total = 0
    llm_latencies: List[float] = []

    print(f"Running empirical benchmark on N={len(dataset)} papers against {MODEL_NAME} @ {OLLAMA_URL}...\n")

    for idx, item in enumerate(dataset, start=1):
        print(f"[{idx}/{len(dataset)}] Evaluating '{item['id']}'...")

        # 1. Ingestion & Retrieval Benchmark
        t0 = time.perf_counter()
        cleaned = sanitizer.clean(item["raw_text"])
        sections, refs = segmenter.segment(cleaned)
        ranked = retriever.rank(sections, top_k=3)
        ing_latencies.append(time.perf_counter() - t0)

        if item["expected_sections"]:
            pred_pairs = {(s["original_heading"].lower(), s["inferred_role"]) for s in sections}
            gold_pairs = {(g["heading"].lower(), g["role"]) for g in item["expected_sections"]}
            tp += len(pred_pairs & gold_pairs)
            fp += len(pred_pairs - gold_pairs)
            fn += len(gold_pairs - pred_pairs)

        retrieved_ids = [r["iso_id"] for r in ranked]
        rel_set = set(item["relevant_iso_ids"])
        p_scores.append(precision_at_k(retrieved_ids, rel_set, k=3))
        r_scores.append(recall_at_k(retrieved_ids, rel_set, k=3))
        ndcg_scores.append(ndcg_at_k(retrieved_ids, rel_set, k=3))

        parsed_paper = {
            "metadata": {"doc_id": f"ISO/WD 2026-0{idx}", "title": item["title"]},
            "ranked_standards": ranked,
            "sections": sections,
            "references": refs,
        }

        # 2. Zero-Shot Baseline (No RAG standards, no Reflexion repair)
        zs_parsed = {**parsed_paper, "ranked_standards": []}
        zs_transformer = NormativeTransformer(
            llm_client=client, prompt_builder=PromptBuilder({}), max_reflection_rounds=0
        )
        zs_draft = zs_transformer.transform(zs_parsed)
        zs_md = assembler.assemble(zs_parsed, zs_draft)
        zs_audit = linter.validate(zs_md, zs_draft, corpus)
        zs_subs = max(1, count_subclauses(zs_draft))
        zs_failed = len(zs_audit["missing_normative_verb_clauses"]) + len(zs_audit["banned_pronoun_violations"])
        zs_total_subs += zs_subs
        zs_compliant_subs += max(0, zs_subs - zs_failed)
        zs_hallucinated_refs += len(zs_audit["hallucinated_iso_refs"])

        # 3. Full Pipeline (TF-IDF RAG + Few-Shot CoT + Two-Pass Reflexion)
        t_llm = time.perf_counter()
        pass0_transformer = NormativeTransformer(
            llm_client=client, prompt_builder=prompt_builder, max_reflection_rounds=0
        )
        draft = pass0_transformer.transform(parsed_paper)
        valid_ids = {s["iso_id"] for s in ranked}
        init_violations = pass0_transformer.audit_draft(draft, valid_ids)
        v_initial_total += len(init_violations)

        for _ in range(2):
            cur_violations = pass0_transformer.audit_draft(draft, valid_ids)
            if not cur_violations:
                break
            draft = pass0_transformer.reflect_and_repair(draft, cur_violations, ranked)

        llm_latencies.append(time.perf_counter() - t_llm)
        v_final_total += len(pass0_transformer.audit_draft(draft, valid_ids))

        full_md = assembler.assemble(parsed_paper, draft)
        full_audit = linter.validate(full_md, draft, corpus)
        full_subs = max(1, count_subclauses(draft))
        full_failed = len(full_audit["missing_normative_verb_clauses"]) + len(full_audit["banned_pronoun_violations"])
        full_total_subs += full_subs
        full_compliant_subs += max(0, full_subs - full_failed)
        full_hallucinated_refs += len(full_audit["hallucinated_iso_refs"])

    # Compute final slide numbers
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    boundary_f1 = (2 * prec * rec / (prec + rec) * 100) if (prec + rec) else 0.0
    avg_ing_lat = sum(ing_latencies) / len(ing_latencies)

    repair_rate = ((v_initial_total - v_final_total) / v_initial_total * 100) if v_initial_total > 0 else 100.0
    zs_compliance_pct = (zs_compliant_subs / zs_total_subs * 100) if zs_total_subs else 0.0
    full_compliance_pct = (full_compliant_subs / full_total_subs * 100) if full_total_subs else 0.0
    zs_halluc_pct = (zs_hallucinated_refs / len(dataset) * 100)
    full_halluc_pct = (full_hallucinated_refs / len(dataset) * 100)
    avg_llm_lat = sum(llm_latencies) / len(llm_latencies)

    print("\n" + "=" * 68)
    print("EMPIRICAL BENCHMARK RESULTS")
    print("=" * 68)
    print(f"Ingestion Boundary F1 & Latency : {boundary_f1:.1f}% / {avg_ing_lat:.3f}s (N={len(dataset)} papers)")
    print(f"Reflexion Repair Rate           : {repair_rate:.1f}% ({v_initial_total} initial -> {v_final_total} remaining)")
    print(f"Retrieval Metrics (k=3)         : P@3={sum(p_scores)/len(p_scores):.2f} | R@3={sum(r_scores)/len(r_scores):.2f} | nDCG@3={sum(ndcg_scores)/len(ndcg_scores):.2f}")
    print(f"Zero-Shot Baseline              : Modal Compliance={zs_compliance_pct:.1f}% | Hallucinated Refs={zs_halluc_pct:.1f}%")
    print(f"Full Pipeline (RAG + Reflexion) : Modal Compliance={full_compliance_pct:.1f}% | Hallucinated Refs={full_halluc_pct:.1f}%")
    print(f"Mean Gemma 31B Latency / Paper  : {avg_llm_lat:.2f}s")
    print("=" * 68)


if __name__ == "__main__":
    main()