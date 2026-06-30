"""Unit tests for the deterministic metrics. These run in CI without an API key.
Extend these as you implement more — green tests on the eval logic are a strong signal.
"""
from eval import metrics


def test_recall_at_k_hit_and_miss():
    assert metrics.recall_at_k(["a", "b", "c"], "b", k=3) == 1.0
    assert metrics.recall_at_k(["a", "b", "c"], "b", k=1) == 0.0
    assert metrics.recall_at_k(["a", "b"], "z", k=2) == 0.0


def test_reciprocal_rank():
    assert metrics.reciprocal_rank(["a", "b", "c"], "a") == 1.0
    assert metrics.reciprocal_rank(["a", "b", "c"], "b") == 0.5
    assert metrics.reciprocal_rank(["a", "b"], "z") == 0.0


def test_refusal_accuracy():
    rows = [
        {"answerable": False, "grounded": False},  # correct refusal
        {"answerable": False, "grounded": True},   # hallucinated
        {"answerable": True, "grounded": True},    # ignored (answerable)
    ]
    assert metrics.refusal_accuracy(rows) == 0.5
