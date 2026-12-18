import asyncio
import os
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import pytest

# Point the app at a separate database before anything imports documind.config.
_BASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+asyncpg://documind:documind@localhost:5434/documind"
)
_parts = urlsplit(_BASE_URL)
TEST_DB_NAME = (_parts.path.lstrip("/") or "documind") + "_test"
TEST_DB_URL = urlunsplit(_parts._replace(path="/" + TEST_DB_NAME))
os.environ["DATABASE_URL"] = TEST_DB_URL

import asyncpg
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from documind.api.deps import get_embedder, get_llm, get_reranker
from documind.config import Settings, get_settings
from documind.ingestion.embedder import FakeEmbedder
from documind.llm.client import FakeLLM
from documind.retrieval.reranker import FakeReranker


def _plain(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://")


async def _create_database() -> None:
    conn = await asyncpg.connect(_plain(_BASE_URL))
    try:
        if not await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", TEST_DB_NAME):
            await conn.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    finally:
        await conn.close()


async def _truncate() -> None:
    conn = await asyncpg.connect(_plain(TEST_DB_URL))
    try:
        existing = await conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
        )
        names = ", ".join(f'"{r["tablename"]}"' for r in existing)
        if names:
            await conn.execute(f"TRUNCATE {names} CASCADE")
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def database() -> str:
    try:
        asyncio.run(_create_database())
    except (OSError, asyncpg.PostgresError) as e:
        pytest.skip(f"Postgres not reachable ({e}); run `docker compose up -d postgres`")
    cfg = Config("alembic.ini")
    cfg.attributes["url"] = TEST_DB_URL
    command.upgrade(cfg, "head")
    return TEST_DB_URL


@pytest.fixture
def clean_db(database: str) -> str:
    asyncio.run(_truncate())
    return database


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder(get_settings().embedding_dim)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def test_settings() -> Settings:
    # the fake embedder's word-overlap scores are lower than real model scores
    # inline ingestion: API tests don't need a running worker (the worker has its own tests)
    return get_settings().model_copy(update={"refusal_min_score": 0.2, "ingest_mode": "inline"})


@pytest.fixture
def api(clean_db, fake_embedder, fake_llm, fake_reranker, test_settings, tmp_path, monkeypatch) -> Iterator[TestClient]:
    """The real app against the test database, with a fake embedder and a temp upload dir."""
    from documind.api.routers import documents
    from main import app

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    app.dependency_overrides[get_embedder] = lambda: fake_embedder
    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_reranker] = lambda: fake_reranker
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def collection_id(api: TestClient) -> str:
    response = api.post("/collections", json={"name": "test"})
    assert response.status_code == 201
    return str(response.json()["id"])
