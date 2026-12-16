import pytest

from documind.retrieval.rrf import reciprocal_rank_fusion


def test_known_lists_give_expected_order():
    vector = ["a", "b", "c"]
    keyword = ["c", "a", "d"]
    fused = reciprocal_rank_fusion([vector, keyword], k=60)

    # a: 1/61 + 1/62, c: 1/63 + 1/61, b: 1/62, d: 1/63
    assert [item for item, _ in fused] == ["a", "c", "b", "d"]
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["d"] == pytest.approx(1 / 63)


def test_agreement_beats_a_single_first_place():
    fused = reciprocal_rank_fusion([["x", "both"], ["y", "both"]])
    assert fused[0][0] == "both"


def test_small_k_rewards_top_ranks_more():
    # with tiny k, being first in one list beats being second in both
    lists = [["solo", "both"], ["other", "both"]]
    assert reciprocal_rank_fusion(lists, k=60)[0][0] == "both"
    assert reciprocal_rank_fusion(lists, k=0)[0][0] in {"solo", "other"}


def test_empty_and_single_list():
    assert reciprocal_rank_fusion([]) == []
    assert [i for i, _ in reciprocal_rank_fusion([["a", "b"]])] == ["a", "b"]
