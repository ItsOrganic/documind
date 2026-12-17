"""Cross-encoder re-ranking.

A bi-encoder (our embedding model) encodes question and chunk separately and compares
two vectors: fast, because chunk vectors are computed once at indexing, but the two
texts never "see" each other. A cross-encoder reads question and chunk together in one
pass and outputs a relevance score: much more precise, but it has to run once per
(question, chunk) pair at query time. So: retrieve 20 candidates cheaply, re-rank only
those 20 with the cross-encoder, keep the top k.
"""

import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("documind.reranker")


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance score per passage, higher is better. Blocking CPU work."""
        ...


class CrossEncoderReranker:
    """ms-marco-MiniLM-L-6-v2 through ONNX Runtime (fastembed): same model the spec names,
    without the multi-GB PyTorch install. Runs on CPU."""

    def __init__(self, model: str, cache_dir: Path) -> None:
        self.name = model
        self.cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        # Loaded on first use, not at startup: the download (~90 MB) and load take
        # seconds, and many deployments never re-rank.
        with self._lock:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                log.info("loading re-ranker %s", self.name)
                self._model = TextCrossEncoder(self.name, cache_dir=str(self.cache_dir))
            return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._load().rerank(query, passages, batch_size=32)]


class CachedReranker:
    """LRU cache of (query, chunk text) -> score in front of another re-ranker.

    The same question is often asked again (retries, evals, popular questions), and the
    cross-encoder is the slowest retrieval step. Keyed by text, not chunk ID, so a
    re-indexed chunk with the same text still hits the cache.
    """

    def __init__(self, inner: Reranker, maxsize: int = 10_000) -> None:
        self.inner = inner
        self.name = inner.name
        self.maxsize = maxsize
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def score(self, query: str, passages: list[str]) -> list[float]:
        scores: dict[int, float] = {}
        missing: list[int] = []
        with self._lock:
            for i, passage in enumerate(passages):
                key = (query, passage)
                if key in self._cache:
                    self._cache.move_to_end(key)
                    scores[i] = self._cache[key]
                else:
                    missing.append(i)
            self.hits += len(scores)
            self.misses += len(missing)
        if missing:
            fresh = self.inner.score(query, [passages[i] for i in missing])
            with self._lock:
                for i, value in zip(missing, fresh, strict=True):
                    scores[i] = value
                    self._cache[(query, passages[i])] = value
                while len(self._cache) > self.maxsize:
                    self._cache.popitem(last=False)
        return [scores[i] for i in range(len(passages))]


class FakeReranker:
    """For tests: scores a passage by how many query words it contains."""

    name = "fake-reranker"

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        words = set(query.lower().split())
        return [float(len(words & set(p.lower().split()))) for p in passages]
