import pytest

from documind.evals.metrics import (
    hit_at_k,
    mean_or_none,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

RANKED = ["a", "b", "c", "d", "e"]


def test_recall_at_k():
    relevant = {"b", "e", "z"}
    assert recall_at_k(RANKED, relevant, 1) == 0
    assert recall_at_k(RANKED, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, relevant, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, {"a"}, 1) == 1


def test_recall_needs_relevant_items():
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 5)


def test_hit_at_k():
    assert hit_at_k(RANKED, {"c"}, 2) == 0
    assert hit_at_k(RANKED, {"c"}, 3) == 1


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {"a"}) == 1
    assert reciprocal_rank(RANKED, {"c", "e"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"z"}) == 0


def test_mrr_over_queries():
    # ranks 1, 2 and not found -> (1 + 0.5 + 0) / 3
    rrs = [reciprocal_rank(RANKED, {"a"}), reciprocal_rank(RANKED, {"b"}), reciprocal_rank(RANKED, {"z"})]
    assert mean_or_none(rrs) == 0.5


def test_mean_skips_missing():
    assert mean_or_none([1.0, None, 0.0]) == 0.5
    assert mean_or_none([None]) is None


def test_percentile():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile([], 50) is None
