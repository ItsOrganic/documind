import httpx
import pytest
from openai import APIStatusError, RateLimitError

from documind.config import Settings
from documind.ingestion.embedder import (
    FakeEmbedder,
    OpenAIEmbedder,
    embedding_text,
    with_backoff,
)


def _error(cls, status: int):
    request = httpx.Request("POST", "http://x/embeddings")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


class _Item:
    def __init__(self, index: int, embedding: list[float]) -> None:
        self.index = index
        self.embedding = embedding


class FakeClient:
    """Stands in for AsyncOpenAI: records batch sizes, fails the first `failures` calls."""

    def __init__(self, dim: int, failures: list[Exception] | None = None) -> None:
        self.dim = dim
        self.failures = list(failures or [])
        self.batches: list[list[str]] = []
        self.embeddings = self

    async def create(self, model: str, input: list[str]):
        if self.failures:
            raise self.failures.pop(0)
        self.batches.append(input)
        data = [_Item(i, [float(i)] * self.dim) for i in range(len(input))]

        class R:
            pass

        r = R()
        r.data = list(reversed(data))  # out of order on purpose
        return r


def settings(**kw) -> Settings:
    return Settings(embedding_dim=4, embedding_batch_size=3, embedding_max_attempts=3, **kw)


async def no_sleep(_: float) -> None:
    pass


async def test_batches_and_keeps_input_order():
    client = FakeClient(dim=4)
    embedder = OpenAIEmbedder(settings(embedding_document_prefix="doc: "), client=client)  # type: ignore[arg-type]

    vectors = await embedder.embed_documents([f"t{i}" for i in range(7)])

    assert [len(b) for b in client.batches] == [3, 3, 1]
    assert client.batches[0][0] == "doc: t0"
    assert [v[0] for v in vectors] == [0, 1, 2, 0, 1, 2, 0]


async def test_wrong_dimension_is_an_error():
    embedder = OpenAIEmbedder(settings(), client=FakeClient(dim=5))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="EMBEDDING_DIM"):
        await embedder.embed_query("q")


async def test_retries_429_and_5xx_then_succeeds():
    calls = 0
    failures = [_error(RateLimitError, 429), _error(APIStatusError, 503)]

    async def call():
        nonlocal calls
        calls += 1
        if failures:
            raise failures.pop(0)
        return "ok"

    assert await with_backoff(call, max_attempts=3, sleep=no_sleep) == "ok"
    assert calls == 3


async def test_gives_up_after_max_attempts():
    async def call():
        raise _error(APIStatusError, 500)

    with pytest.raises(APIStatusError):
        await with_backoff(call, max_attempts=2, sleep=no_sleep)


async def test_does_not_retry_client_errors():
    calls = 0

    async def call():
        nonlocal calls
        calls += 1
        raise _error(APIStatusError, 400)

    with pytest.raises(APIStatusError):
        await with_backoff(call, max_attempts=5, sleep=no_sleep)
    assert calls == 1


async def test_fake_embedder_is_deterministic_and_unit_length():
    e = FakeEmbedder(dim=64)
    a, b = await e.embed_documents(["hello world", "hello world"])
    assert a == b
    assert abs(sum(x * x for x in a) - 1) < 1e-9


def test_embedding_text_prepends_headings():
    assert embedding_text("body", ["A", "B"]) == "A > B\n\nbody"
    assert embedding_text("body", []) == "body"
