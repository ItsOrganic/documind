from documind.retrieval.reranker import CachedReranker, FakeReranker


def test_cache_only_scores_new_pairs():
    inner = FakeReranker()
    cached = CachedReranker(inner, maxsize=10)

    first = cached.score("invoices monthly", ["invoices go out monthly", "support by email"])
    second = cached.score("invoices monthly", ["support by email", "invoices go out monthly", "new text"])

    assert first == [2.0, 0.0]
    assert second == [0.0, 2.0, 0.0]
    assert (cached.hits, cached.misses) == (2, 3)
    assert inner.calls == 2


def test_cache_evicts_least_recently_used():
    cached = CachedReranker(FakeReranker(), maxsize=2)
    cached.score("q", ["a"])
    cached.score("q", ["b"])
    cached.score("q", ["a"])  # a is now the most recent
    cached.score("q", ["c"])  # evicts b
    misses = cached.misses
    cached.score("q", ["a"])
    assert cached.misses == misses
    cached.score("q", ["b"])
    assert cached.misses == misses + 1
