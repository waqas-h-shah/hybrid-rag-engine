import math

import pytest

from hybrid_rag.eval.metrics import mean_reciprocal_rank, ndcg_at_k, phrase_recall, recall_at_k


def test_recall_mrr_and_ndcg() -> None:
    retrieved = ["c2", "c1", "c3"]
    relevant = {"c1", "c3"}
    assert recall_at_k(retrieved, relevant, k=1) == 0.0
    assert recall_at_k(retrieved, relevant, k=3) == 1.0
    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert mean_reciprocal_rank(["x"], relevant) == 0.0

    gains_dcg = 0.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    ideal = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(gains_dcg / ideal)
    assert ndcg_at_k(["c1"], {"c1"}, k=5) == pytest.approx(1.0)
    assert ndcg_at_k(["c2"], set(), k=5) == 0.0


def test_phrase_recall() -> None:
    assert phrase_recall("Latency dropped by 37% after the change.", ["37%", "missing"]) == 0.5
    assert phrase_recall("nothing", []) == 0.0
