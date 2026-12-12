from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from documind.config import Settings
from documind.llm.client import LLM, Completion
from documind.llm.prompts import (
    ContextChunk,
    build_messages,
    label_chunks,
    order_for_context,
    select_within_budget,
)
from documind.retrieval.service import Retriever
from documind.retrieval.types import SearchMode, SearchQuery


@dataclass
class AskQuery:
    question: str
    collection_id: UUID
    top_k: int = 5
    mode: SearchMode = "vector"
    rerank: bool = False
    document_id: UUID | None = None


@dataclass
class RagAnswer:
    text: str
    context: list[ContextChunk]
    completion: Completion | None = None
    timings_ms: dict[str, int] = field(default_factory=dict)


class AnswerService:
    """embed question -> search -> fit chunks in the budget -> prompt -> LLM."""

    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    async def retrieve_context(self, session: AsyncSession, q: AskQuery) -> list[ContextChunk]:
        hits = await self.retriever.search(
            session,
            SearchQuery(
                query=q.question,
                collection_id=q.collection_id,
                top_k=q.top_k,
                mode=q.mode,
                rerank=q.rerank,
                document_id=q.document_id,
            ),
        )
        hits = select_within_budget(hits, self.settings.context_budget_tokens)
        return label_chunks(order_for_context(hits))

    async def ask(self, session: AsyncSession, q: AskQuery) -> RagAnswer:
        context = await self.retrieve_context(session, q)
        completion = await self.llm.complete(build_messages(q.question, context), endpoint="/ask")
        return RagAnswer(text=completion.text.strip(), context=context, completion=completion)
