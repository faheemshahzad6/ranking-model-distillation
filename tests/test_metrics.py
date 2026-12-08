import math

import pytest

from rmd.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k


def test_ndcg_perfect_and_empty():
    rels = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], rels) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "d"], rels) == 0.0


def test_ndcg_hand_computed():
    # One relevant doc at rank 2, one missing: DCG = 1/log2(3), IDCG = 1 + 1/log2(3).
    rels = {"a": 1, "b": 1}
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a", "y"], rels) == pytest.approx(expected)


def test_ndcg_uses_grades():
    rels = {"a": 2, "b": 1}
    assert ndcg_at_k(["b", "a"], rels) < ndcg_at_k(["a", "b"], rels) == pytest.approx(1.0)


def test_mrr_and_cutoff():
    rels = {"a": 1}
    assert mrr_at_k(["x", "y", "a"], rels) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"] * 10 + ["a"], rels, k=10) == 0.0


def test_recall():
    rels = {"a": 1, "b": 1, "c": 0}
    assert recall_at_k(["a", "x"], rels) == 0.5
    assert recall_at_k(["x"], {"a": 0}) == 0.0


def test_evaluate_run_counts_missing_queries_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 0}}
    result = evaluate_run({"q1": ["a"]}, qrels)
    assert result["queries"] == 2  # q3 has no relevant doc and is not counted
    assert result["ndcg@10"] == pytest.approx(0.5)
