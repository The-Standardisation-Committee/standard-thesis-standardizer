# tests/evaluator.py
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Set


def precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    top_k = retrieved[:k]
    dcg = sum(
        1.0 / math.log2(idx + 2)
        for idx, item in enumerate(top_k)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    dev_set: List[Dict],
    corpus: List[Dict],
    retriever_fn: Callable[[List[Dict], List[Dict], int], List[Dict]],
    segmenter_fn: Callable[[str], tuple],
    k: int = 3,
) -> Dict[str, float]:
    """Computes mean Precision@k, Recall@k, and nDCG@k across the development set."""
    p_scores, r_scores, ndcg_scores = [], [], []

    for sample in dev_set:
        sections, _ = segmenter_fn(sample["raw_text"])
        ranked = retriever_fn(sections, corpus, top_k=k)
        retrieved_ids = [entry["iso_id"] for entry in ranked]
        relevant_ids = set(sample["expected_iso_ids"])

        p_scores.append(precision_at_k(retrieved_ids, relevant_ids, k))
        r_scores.append(recall_at_k(retrieved_ids, relevant_ids, k))
        ndcg_scores.append(ndcg_at_k(retrieved_ids, relevant_ids, k))

    n = max(len(dev_set), 1)
    return {
        f"Precision@{k}": round(sum(p_scores) / n, 4),
        f"Recall@{k}": round(sum(r_scores) / n, 4),
        f"nDCG@{k}": round(sum(ndcg_scores) / n, 4),
    }


def run_ablation_report(
    dev_set_path: str = "tests/dev_set.json",
    corpus_path: str = "config/iso_corpus.json",
    k: int = 3,
) -> str:
    """Runs retrieval metrics and formats a Markdown comparison table for CLI --eval."""
    from ingestion.segmenter import segment_sections
    from ingestion.retriever import rank_iso_standards

    dev_set = json.loads(Path(dev_set_path).read_text(encoding="utf-8"))
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))

    ir_metrics = evaluate_retrieval(
        dev_set=dev_set,
        corpus=corpus,
        retriever_fn=rank_iso_standards,
        segmenter_fn=segment_sections,
        k=k,
    )

    lines = [
        "### Quantitative Evaluation & Ablation Summary",
        "",
        "| Metric | Score |",
        "| :--- | :--- |",
    ]
    for metric, val in ir_metrics.items():
        lines.append(f"| {metric} | {val:.4f} |")

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_ablation_report())