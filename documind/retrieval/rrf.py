from collections.abc import Hashable, Sequence

RRF_K = 60


def reciprocal_rank_fusion[T: Hashable](rankings: Sequence[Sequence[T]], k: int = RRF_K) -> list[tuple[T, float]]:
    """Merge ranked lists: score(d) = sum over lists of 1 / (k + rank of d in that list).

    Only ranks are used, never the raw scores: cosine similarity (0..1) and ts_rank_cd
    (unbounded, depends on document length and term counts) are on different scales,
    so adding them would let one system dominate. k = 60 (from the original paper)
    flattens the curve so a document ranked well by both lists beats one ranked first
    by only one list.

    Returns (item, score) best first; ties keep first-seen order, which is stable.
    """
    scores: dict[T, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
