import asyncio
import hashlib
import logging
import math
import random
from collections.abc import Awaitable, Callable
from typing import Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from documind.config import Settings
from documind.ingestion.ratelimit import RateLimiter

log = logging.getLogger("documind.embedder")


class Embedder(Protocol):
    model: str

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


def is_retryable(exc: BaseException) -> bool:
    """429 and 5xx are worth retrying; 400/401/404 will fail the same way every time."""
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code >= 500


async def with_backoff[T](
    call: Callable[[], Awaitable[T]],
    max_attempts: int,
    base_delay: float = 0.5,
    max_delay: float = 20.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Retry `call` on retryable errors with exponential backoff and full jitter.

    Delays grow 0.5s, 1s, 2s, 4s... capped at max_delay, and each one is a random value
    up to that size, so many workers that failed together don't all retry together.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return await call()
        except Exception as exc:
            if attempt == max_attempts or not is_retryable(exc):
                raise
            delay = random.uniform(0, min(max_delay, base_delay * 2 ** (attempt - 1)))
            log.warning(
                "embedding attempt %d/%d failed (%s), retrying in %.2fs",
                attempt, max_attempts, type(exc).__name__, delay,
            )
            await sleep(delay)
    raise AssertionError("unreachable")


class OpenAIEmbedder:
    """Any OpenAI-compatible /embeddings endpoint: OpenAI, Ollama, vLLM..."""

    def __init__(
        self, settings: Settings, client: AsyncOpenAI | None = None, max_rps: float = 0.0
    ) -> None:
        """max_rps > 0 rate-limits requests (the worker uses it; API queries are not limited)."""
        # max_retries=0: the SDK has its own retry; we use ours so it is visible and testable
        self.client = client or AsyncOpenAI(
            base_url=settings.embedding_url, api_key=settings.embedding_key, max_retries=0
        )
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.batch_size = settings.embedding_batch_size
        self.max_attempts = settings.embedding_max_attempts
        self.query_prefix = settings.embedding_query_prefix
        self.document_prefix = settings.embedding_document_prefix
        self.limiter = RateLimiter(max_rps)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [self.document_prefix + t for t in texts[start : start + self.batch_size]]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed_batch([self.query_prefix + text]))[0]

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        async def call() -> list[list[float]]:
            await self.limiter.acquire()
            response = await self.client.embeddings.create(model=self.model, input=batch)
            # the API may return items out of order; `index` says which input each belongs to
            return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]

        vectors = await with_backoff(call, self.max_attempts)
        if len(vectors) != len(batch):
            raise ValueError(f"asked for {len(batch)} embeddings, got {len(vectors)}")
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(
                f"model {self.model} returned {len(vectors[0])} dimensions, "
                f"but EMBEDDING_DIM is {self.dim}"
            )
        return vectors


class FakeEmbedder:
    """Deterministic vectors for tests: same text, same vector, no network.

    Built from word hashes, so texts that share words get a positive cosine similarity,
    which is enough to test that search returns the chunk containing the query words.
    """

    def __init__(self, dim: int, model: str = "fake-embedder") -> None:
        self.dim = dim
        self.model = model

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            h = int.from_bytes(hashlib.sha256(word.strip(".,:;!?()\"'").encode()).digest()[:8])
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        if norm == 1.0 and not any(v):
            v[0] = 1.0  # pgvector can't compute cosine distance for an all-zero vector
        return [x / norm for x in v]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def embedding_text(content: str, heading_path: list[str]) -> str:
    """Headings aren't in a chunk's content; adding them lets "docker" match a Docker section."""
    if not heading_path:
        return content
    return " > ".join(heading_path) + "\n\n" + content
