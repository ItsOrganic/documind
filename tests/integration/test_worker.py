"""Upload -> event -> worker -> indexed, against the real Redis and Postgres from compose."""

import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from io import BytesIO
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from redis.asyncio import Redis
from sqlalchemy import func, select

from documind.api.deps import get_embedder, get_llm, get_settings
from documind.config import Settings
from documind.db.models import Chunk
from documind.db.session import make_engine, make_sessionmaker
from documind.ingestion.embedder import FakeEmbedder
from documind.ingestion.events import DOCUMENT_FAILED, DOCUMENT_INDEXED, decode
from documind.ingestion.streams import Streams
from documind.ingestion.worker import IngestionWorker

pytestmark = pytest.mark.db

DOC_V1 = b"# Billing\n\nInvoices are sent monthly.\n\n# Support\n\nSupport is by email.\n"
DOC_V2 = b"# Billing\n\nInvoices are sent monthly.\n\n# Support\n\nSupport is by phone and email.\n"


class FlakyEmbedder(FakeEmbedder):
    """Fails the first `failures` calls, like an embedding server that is down."""

    def __init__(self, dim: int, failures: int) -> None:
        super().__init__(dim)
        self.failures = failures
        self.texts: list[str] = []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.failures:
            self.failures -= 1
            raise ConnectionError("embedding server unreachable")
        self.texts.extend(texts)
        return await super().embed_documents(texts)


@pytest.fixture
def queue_settings(test_settings: Settings) -> Settings:
    suffix = uuid4().hex[:8]  # isolate each test's streams
    return test_settings.model_copy(
        update={
            "ingest_mode": "queue",
            "ingest_stream": f"test.ingest.{suffix}",
            "events_stream": f"test.events.{suffix}",
            "dlq_stream": f"test.dlq.{suffix}",
            "worker_claim_idle_ms": 0,
            "worker_block_ms": 10,
        }
    )


@pytest.fixture
def client(clean_db, queue_settings, fake_embedder, fake_llm, tmp_path, monkeypatch) -> Iterator[TestClient]:
    from documind.api.routers import documents
    from main import app

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    app.dependency_overrides[get_settings] = lambda: queue_settings
    app.dependency_overrides[get_embedder] = lambda: fake_embedder
    app.dependency_overrides[get_llm] = lambda: fake_llm
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@dataclass
class Env:
    streams: Streams
    settings: Settings
    sessionmaker: object

    def worker(self, embedder: FakeEmbedder, name: str = "w1") -> IngestionWorker:
        return IngestionWorker(self.streams, self.sessionmaker, embedder, self.settings, name=name)  # type: ignore[arg-type]

    async def events(self, stream: str) -> list[tuple[str, dict]]:
        return [decode(fields) for _, fields in await self.streams.range(stream)]

    async def chunk_count(self) -> int:
        async with self.sessionmaker() as session:  # type: ignore[operator]
            return int(await session.scalar(select(func.count()).select_from(Chunk)))


@pytest.fixture
async def env(clean_db, queue_settings) -> AsyncIterator[Env]:
    redis = Redis.from_url(queue_settings.redis_url, decode_responses=True)
    try:
        await redis.ping()
    except OSError:
        pytest.skip("Redis not reachable; run `docker compose up -d redis`")
    engine = make_engine(clean_db)
    yield Env(Streams(redis), queue_settings, make_sessionmaker(engine))
    s = queue_settings
    await redis.delete(s.ingest_stream, s.events_stream, s.dlq_stream)
    await redis.aclose()
    await engine.dispose()


def upload(client: TestClient, collection: str, name: str, data: bytes):
    return client.post(f"/collections/{collection}/documents", files={"file": (name, BytesIO(data))})


@pytest.fixture
def collection(client) -> str:
    return client.post("/collections", json={"name": "c"}).json()["id"]


async def drain(worker: IngestionWorker) -> None:
    await worker.ensure_group()
    await worker.process_batch(await worker._read("0"))
    while batch := await worker._read(">", block=10):
        await worker.process_batch(batch)


async def test_upload_returns_202_and_the_worker_indexes(client, collection, env, fake_embedder):
    r = upload(client, collection, "guide.md", DOC_V1)
    assert r.status_code == 202
    assert r.json()["status"] == "uploaded"
    document_id = r.json()["document_id"]

    await drain(env.worker(fake_embedder))

    doc = client.get(f"/documents/{document_id}").json()
    assert doc["status"] == "indexed" and doc["chunk_count"] == 2
    [(event_type, data)] = await env.events(env.settings.events_stream)
    assert event_type == DOCUMENT_INDEXED
    assert data["document_id"] == document_id and data["embedded_count"] == 2
    assert await env.streams.pending_count(env.settings.ingest_stream, env.settings.worker_group) == 0


async def test_same_bytes_again_is_a_duplicate(client, collection, env, fake_embedder):
    first = upload(client, collection, "guide.md", DOC_V1).json()
    again = upload(client, collection, "copy-of-guide.md", DOC_V1)

    assert again.status_code == 200
    assert again.json()["duplicate"] is True
    assert again.json()["document_id"] == first["document_id"]
    assert await env.streams.length(env.settings.ingest_stream) == 1  # nothing new queued


async def test_changed_file_only_re_embeds_changed_chunks(client, collection, env):
    embedder = FlakyEmbedder(env.settings.embedding_dim, failures=0)
    first = upload(client, collection, "guide.md", DOC_V1).json()
    await drain(env.worker(embedder))

    second = upload(client, collection, "guide.md", DOC_V2).json()
    assert second["document_id"] == first["document_id"]  # same name: new version, same document
    embedder.texts.clear()
    await drain(env.worker(embedder))

    assert len(embedder.texts) == 1 and "phone" in embedder.texts[0]
    indexed = [d for t, d in await env.events(env.settings.events_stream) if t == DOCUMENT_INDEXED]
    assert (indexed[-1]["embedded_count"], indexed[-1]["skipped_unchanged"]) == (1, 1)
    assert await env.chunk_count() == 2


async def test_crashed_worker_message_is_reclaimed_without_duplicates(client, collection, env, fake_embedder):
    document_id = upload(client, collection, "guide.md", DOC_V1).json()["document_id"]

    crashed = env.worker(fake_embedder, name="crashed")
    await crashed.ensure_group()
    assert len(await crashed._read(">")) == 1  # delivered, never acknowledged: the worker "died"

    rescuer = env.worker(fake_embedder, name="rescuer")
    await rescuer.process_batch(await rescuer.reclaim())  # XAUTOCLAIM (idle threshold is 0 in tests)
    # the crashed worker comes back and re-reads its own pending list: already handled
    await crashed.process_batch(await crashed._read("0"))

    assert client.get(f"/documents/{document_id}").json()["status"] == "indexed"
    assert await env.chunk_count() == 2


async def test_running_the_same_job_twice_is_idempotent(client, collection, env, fake_embedder):
    upload(client, collection, "guide.md", DOC_V1)
    worker = env.worker(fake_embedder)
    await worker.ensure_group()
    [(message_id, fields)] = await worker._read(">")
    await worker.handle(message_id, fields)
    await worker.handle(message_id, fields)  # at-least-once: a redelivery
    assert await env.chunk_count() == 2


async def test_unparseable_file_fails_at_once_without_retries(client, collection, env, fake_embedder):
    document_id = upload(client, collection, "notes.txt", b"a" * 5000 + b"\xff\xfe").json()["document_id"]

    await drain(env.worker(fake_embedder))

    doc = client.get(f"/documents/{document_id}").json()
    assert doc["status"] == "failed" and "UTF-8" in doc["error"]
    [(event_type, data)] = await env.events(env.settings.events_stream)
    assert event_type == DOCUMENT_FAILED and data["attempts"] == 1
    assert await env.streams.range(env.settings.dlq_stream) == []


async def test_three_transient_failures_go_to_the_dead_letter_queue(client, collection, env):
    document_id = upload(client, collection, "guide.md", DOC_V1).json()["document_id"]
    worker = env.worker(FlakyEmbedder(env.settings.embedding_dim, failures=5))
    await worker.ensure_group()

    await worker.process_batch(await worker._read(">"))  # attempt 1 fails, stays pending
    await worker.process_batch(await worker.reclaim())    # attempt 2
    assert client.get(f"/documents/{document_id}").json()["status"] == "indexing"
    await worker.process_batch(await worker.reclaim())    # attempt 3 -> DLQ

    [(_, entry)] = await env.streams.range(env.settings.dlq_stream)
    assert entry["attempts"] == "3" and "unreachable" in entry["error"]
    assert json.loads(entry["data"])["document_id"] == document_id
    assert client.get(f"/documents/{document_id}").json()["status"] == "failed"
    assert await env.streams.pending_count(env.settings.ingest_stream, env.settings.worker_group) == 0


def test_dlq_cli_redrives_a_message(client, collection, env, monkeypatch, capsys):
    from documind.ingestion import dlq

    document_id = upload(client, collection, "guide.md", DOC_V1).json()["document_id"]
    monkeypatch.setattr(dlq, "get_settings", lambda: env.settings)

    import asyncio

    async def fail_three_times() -> None:
        redis = Redis.from_url(env.settings.redis_url, decode_responses=True)
        engine = make_engine(env.settings.database_url)
        worker = IngestionWorker(Streams(redis), make_sessionmaker(engine),
                                 FlakyEmbedder(env.settings.embedding_dim, failures=3), env.settings)
        await worker.ensure_group()
        await worker.process_batch(await worker._read(">"))
        await worker.process_batch(await worker.reclaim())
        await worker.process_batch(await worker.reclaim())
        await redis.aclose()
        await engine.dispose()

    asyncio.run(fail_three_times())
    monkeypatch.setattr("sys.argv", ["dlq", "redrive", "--all"])
    assert dlq.main() == 0
    assert client.get(f"/documents/{document_id}").json()["status"] == "uploaded"
