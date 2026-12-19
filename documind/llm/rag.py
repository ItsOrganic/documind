import time
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from documind.config import Settings
from documind.llm.citations import (
    ValidatedCitation,
    citations_from_text,
    strip_invalid_labels,
    validate_citations,
)
from documind.llm.client import LLM, Completion
from documind.llm.prompts import (
    REFUSAL_MESSAGE,
    ContextChunk,
    build_messages,
    label_chunks,
    order_for_context,
    select_within_budget,
)
from documind.llm.structured import Confidence, complete_structured
from documind.observability.metrics import STAGE_LATENCY
from documind.observability.tracing import stage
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
class Retrieved:
    context: list[ContextChunk]
    best_score: float | None  # cosine similarity of the closest hit; None if no hits


@dataclass
class RagAnswer:
    text: str
    context: list[ContextChunk]
    citations: list[ValidatedCitation] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    confidence: Confidence = "low"
    refused: bool = False
    refusal_reason: str | None = None  # "low_score" (no LLM call) or "model"
    best_score: float | None = None
    completions: list[Completion] = field(default_factory=list)
    timings_ms: dict[str, int] = field(default_factory=dict)

    @property
    def model(self) -> str | None:
        return self.completions[-1].model if self.completions else None

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens or 0 for c in self.completions)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens or 0 for c in self.completions)


def _timed(timings: dict[str, int], name: str) -> AbstractContextManager[object]:
    return stage(name, timings)


class AnswerService:
    """embed question -> search -> refuse or prompt -> LLM -> validate citations."""

    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        self.retrieval_timings_ms: dict[str, int] = {}
        self.last_retrieved: Retrieved | None = None  # for the query log, also on errors

    async def retrieve(self, session: AsyncSession, q: AskQuery) -> Retrieved:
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
        self.retrieval_timings_ms = dict(self.retriever.timings_ms)
        best = max((h.similarity for h in hits if h.similarity is not None), default=None)
        kept = select_within_budget(hits, self.settings.context_budget_tokens)
        self.last_retrieved = Retrieved(context=label_chunks(order_for_context(kept)), best_score=best)
        return self.last_retrieved

    def should_refuse(self, retrieved: Retrieved) -> bool:
        """Refuse without calling the LLM when nothing retrieved looks relevant enough.

        Cheaper and more reliable than hoping the model notices the chunks are off-topic.
        """
        return (
            not retrieved.context
            or retrieved.best_score is None
            or retrieved.best_score < self.settings.refusal_min_score
        )

    def _refusal(self, retrieved: Retrieved, timings: dict[str, int]) -> RagAnswer:
        return RagAnswer(
            text=REFUSAL_MESSAGE,
            context=retrieved.context,
            confidence="high",
            refused=True,
            refusal_reason="low_score",
            best_score=retrieved.best_score,
            timings_ms=timings,
        )

    async def ask(self, session: AsyncSession, q: AskQuery) -> RagAnswer:
        """Structured answer: JSON from the model, validated, retried once if invalid."""
        timings: dict[str, int] = {}
        with _timed(timings, "retrieve"):
            retrieved = await self.retrieve(session, q)
        timings.update(self.retrieval_timings_ms)
        if self.should_refuse(retrieved):
            return self._refusal(retrieved, timings)

        messages = build_messages(q.question, retrieved.context, structured=True)
        with _timed(timings, "llm"):
            parsed, completions = await complete_structured(self.llm, messages, endpoint="/ask")

        answer = parsed.to_answer()
        if answer.refused:
            return RagAnswer(
                text=answer.answer or REFUSAL_MESSAGE,
                context=retrieved.context,
                confidence=answer.confidence,
                refused=True,
                refusal_reason="model",
                best_score=retrieved.best_score,
                completions=completions,
                timings_ms=timings,
            )

        check = validate_citations(answer.citations, retrieved.context)
        text, invalid_inline = strip_invalid_labels(answer.answer, retrieved.context)
        confidence = answer.confidence
        if not check.citations:
            confidence = "low"  # an answer with nothing to back it up is not "high"
        return RagAnswer(
            text=text.strip(),
            context=retrieved.context,
            citations=check.citations,
            invalid_citations=list(dict.fromkeys(check.invalid_labels + invalid_inline)),
            confidence=confidence,
            best_score=retrieved.best_score,
            completions=completions,
            timings_ms=timings,
        )

    async def stream(self, session: AsyncSession, q: AskQuery) -> AsyncIterator[tuple[str, Any]]:
        """Yield (event, data): many "token", then one "citations", then one "done".

        Tokens go to the client as they arrive, so an invalid [C9] can't be removed from
        text already sent; the citations event lists only valid ones, and "done" names
        the invalid labels so the client can flag them.
        """
        timings: dict[str, int] = {}
        with _timed(timings, "retrieve"):
            retrieved = await self.retrieve(session, q)
        timings.update(self.retrieval_timings_ms)

        if self.should_refuse(retrieved):
            yield "token", REFUSAL_MESSAGE
            yield "citations", []
            yield "done", {"refused": True, "refusal_reason": "low_score", "invalid_citations": [], "timings_ms": timings}
            return

        parts: list[str] = []
        usage = Completion(text="", model=self.llm.model, prompt_tokens=None, completion_tokens=None)
        start = time.perf_counter()
        async for event in self.llm.stream(
            build_messages(q.question, retrieved.context), endpoint="/ask/stream"
        ):
            if event.delta:
                if not parts:
                    first = time.perf_counter() - start
                    timings["llm_first_token"] = round(first * 1000)
                    STAGE_LATENCY.labels(stage="llm_first_token").observe(first)
                parts.append(event.delta)
                yield "token", event.delta
            if event.prompt_tokens is not None:
                usage.prompt_tokens = event.prompt_tokens
                usage.completion_tokens = event.completion_tokens
        elapsed = time.perf_counter() - start
        timings["llm"] = round(elapsed * 1000)
        STAGE_LATENCY.labels(stage="llm").observe(elapsed)

        text = "".join(parts)
        _, invalid = strip_invalid_labels(text, retrieved.context)
        citations = citations_from_text(text, retrieved.context)
        by_label = {c.label: c for c in retrieved.context}
        yield "citations", [citation_payload(c, by_label[c.label]) for c in citations]
        yield "done", {
            "refused": REFUSAL_MESSAGE.lower() in text.lower(),
            "cited_chunk_ids": [str(c.chunk_id) for c in citations],
            "invalid_citations": invalid,
            "model": usage.model,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "timings_ms": timings,
        }


def citation_payload(c: ValidatedCitation, chunk: ContextChunk) -> dict[str, Any]:
    h = chunk.hit
    return {
        "label": c.label,
        "chunk_id": str(c.chunk_id),
        "quote": c.quote,
        "quote_found": c.quote_found,
        "document_id": str(h.document_id),
        "document_title": h.document_title,
        "page": h.page,
        "heading_path": h.heading_path,
        "content": h.content,
    }
