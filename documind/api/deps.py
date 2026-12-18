from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from documind.config import Settings, get_settings
from documind.ingestion.embedder import Embedder
from documind.ingestion.streams import Streams
from documind.llm.client import LLM
from documind.llm.rag import AnswerService
from documind.retrieval.reranker import Reranker
from documind.retrieval.service import Retriever


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.sessionmaker() as session:
        yield session


def get_embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


def get_streams(request: Request) -> Streams:
    streams: Streams = request.app.state.streams
    return streams


def get_llm(request: Request) -> LLM:
    llm: LLM = request.app.state.llm
    return llm


def get_reranker(request: Request) -> Reranker | None:
    reranker: Reranker | None = getattr(request.app.state, "reranker", None)
    return reranker


def get_retriever(
    embedder: Annotated[Embedder, Depends(get_embedder)],
    settings: Annotated[Settings, Depends(get_settings)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
) -> Retriever:
    return Retriever(embedder, settings, reranker)


def get_answer_service(
    retriever: Annotated[Retriever, Depends(get_retriever)],
    llm: Annotated[LLM, Depends(get_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AnswerService:
    return AnswerService(retriever, llm, settings)


SessionDep = Annotated[AsyncSession, Depends(get_session)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
StreamsDep = Annotated[Streams, Depends(get_streams)]
LLMDep = Annotated[LLM, Depends(get_llm)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
AnswerServiceDep = Annotated[AnswerService, Depends(get_answer_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
