# tests/test_eval_metrics.py
import pytest
from tests.evaluator import precision_at_k, recall_at_k, ndcg_at_k


def test_ir_ranking_metrics_math():
    retrieved = ["ISO/IEC 25010:2023", "ISO 9001:2015", "ISO/IEC 27001:2022"]
    relevant = {"ISO/IEC 25010:2023", "ISO/IEC 27001:2022"}

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)
    # Ideal DCG for 2 relevant docs at positions 1 & 2: 1/log2(2) + 1/log2(3) = 1.6309
    # Actual DCG for relevant docs at positions 1 & 3: 1/log2(2) + 1/log2(4) = 1.5
    assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(1.5 / 1.63092975, rel=1e-4)