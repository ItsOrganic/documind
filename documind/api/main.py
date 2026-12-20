from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app
from redis.asyncio import Redis

from documind.api.routers import ask, chat, collections, documents, evals, health, search, ui
from documind.config import get_settings
from documind.db.session import make_engine, make_sessionmaker
from documind.ingestion.embedder import OpenAIEmbedder
from documind.ingestion.streams import Streams
from documind.llm.client import OpenAICompatibleLLM
from documind.observability.log import setup_logging
from documind.observability.tracing import setup_tracing
from documind.retrieval.reranker import CachedReranker, CrossEncoderReranker

setup_logging()
setup_tracing("documind-api", get_settings().otel_exporter)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Like Go's main(): build shared clients once, hand them to handlers, close them on shutdown.
    settings = get_settings()
    engine = make_engine(settings.database_url)
    app.state.sessionmaker = make_sessionmaker(engine)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    app.state.streams = Streams(redis)
    app.state.settings = settings
    app.state.embedder = OpenAIEmbedder(settings)
    app.state.llm = OpenAICompatibleLLM(settings)
    app.state.reranker = (
        CachedReranker(
            CrossEncoderReranker(settings.reranker_model, settings.reranker_cache_dir),
            settings.rerank_cache_size,
        )
        if settings.reranker_model
        else None
    )
    yield
    await redis.aclose()
    await engine.dispose()


app = FastAPI(title="DocuMind", lifespan=lifespan)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(collections.router)
app.include_router(documents.router)
app.include_router(search.router)
app.include_router(ask.router)
app.include_router(evals.router)
app.include_router(ui.router)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

# Prometheus scrapes this. Mounted as a sub-app so it isn't in the OpenAPI schema.
app.mount("/metrics", make_asgi_app())


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/ui/collections")
