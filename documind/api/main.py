from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from documind.api.routers import ask, chat, collections, documents, evals, health, search
from documind.config import get_settings
from documind.db.session import make_engine, make_sessionmaker
from documind.ingestion.embedder import OpenAIEmbedder
from documind.llm.client import OpenAICompatibleLLM
from documind.observability.log import setup_logging

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Like Go's main(): build shared clients once, hand them to handlers, close them on shutdown.
    settings = get_settings()
    engine = make_engine(settings.database_url)
    app.state.sessionmaker = make_sessionmaker(engine)
    app.state.embedder = OpenAIEmbedder(settings)
    app.state.llm = OpenAICompatibleLLM(settings)
    yield
    await engine.dispose()


app = FastAPI(title="DocuMind", lifespan=lifespan)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(collections.router)
app.include_router(documents.router)
app.include_router(search.router)
app.include_router(ask.router)
app.include_router(evals.router)
