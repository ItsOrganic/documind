"""Retrieval metrics. Pure functions over ranked lists, so they're easy to test by hand.

`relevant` is the set of chunk IDs that contain the answer; `ranked` is what search
returned, best first.
"""

import math
from collections.abc import Hashable, Sequence
from statistics import mean

K_VALUES = (1, 3, 5, 10)


def recall_at_k[T: Hashable](ranked: Sequence[T], relevant: set[T], k: int) -> float:
    """Share of the relevant chunks that appear in the top k."""
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def hit_at_k[T: Hashable](ranked: Sequence[T], relevant: set[T], k: int) -> float:
    """1.0 if at least one relevant chunk is in the top k. Averaged, this is the hit rate."""
    return 1.0 if relevant.intersection(ranked[:k]) else 0.0


def reciprocal_rank[T: Hashable](ranked: Sequence[T], relevant: set[T]) -> float:
    """1/rank of the first relevant chunk; 0 if none was retrieved. Averaged, this is MRR."""
    for rank, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean_or_none(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile: p50 is the median, p95 the value 95% of requests stay under."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[index]
