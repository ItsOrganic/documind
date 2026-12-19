"""Record one answered question: Prometheus counters plus a query_logs row."""

import hashlib
import logging
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from documind.config import Settings
from documind.db.models import QueryLog
from documind.llm.prompts import PROMPT_VERSION
from documind.llm.rag import AskQuery, Retrieved
from documind.observability.cost import llm_cost_usd
from documind.observability.metrics import ASK_REQUESTS, COST, INVALID_CITATIONS, REFUSALS, TOKENS

log = logging.getLogger(__name__)


def question_hash(question: str) -> str:
    # normalise case and spacing so trivially different copies group together
    return hashlib.sha256(" ".join(question.lower().split()).encode()).hexdigest()


async def record_query(
    session: AsyncSession,
    settings: Settings,
    *,
    endpoint: str,
    q: AskQuery,
    retrieved: Retrieved | None,
    cited_ids: list[UUID],
    refused: bool,
    refusal_reason: str | None,
    model: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    invalid_citations: int,
    timings_ms: dict[str, Any],
    error: str | None = None,
) -> None:
    cost = llm_cost_usd(settings, prompt_tokens, completion_tokens)
    outcome = "error" if error else "refused" if refused else "answered"
    ASK_REQUESTS.labels(endpoint=endpoint, outcome=outcome).inc()
    if refused:
        REFUSALS.labels(reason=refusal_reason or "model").inc()
    if model:
        TOKENS.labels(model=model, kind="prompt").inc(prompt_tokens)
        TOKENS.labels(model=model, kind="completion").inc(completion_tokens)
        COST.labels(model=model).inc(cost)
    if invalid_citations:
        INVALID_CITATIONS.inc(invalid_citations)

    context = retrieved.context if retrieved else []
    row = QueryLog(
        endpoint=endpoint,
        collection_id=q.collection_id,
        question_hash=question_hash(q.question),
        question=q.question if settings.log_question_text else None,
        mode=q.mode,
        rerank=q.rerank,
        retrieved_ids=[c.hit.chunk_id for c in context],
        scores=[c.hit.score for c in context],
        best_score=retrieved.best_score if retrieved else None,
        cited_ids=cited_ids,
        refused=refused,
        refusal_reason=refusal_reason,
        model=model,
        prompt_version=PROMPT_VERSION,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
        latency_ms=timings_ms,
        error=error,
    )
    # Logging must never fail the user's request.
    try:
        session.add(row)
        await session.commit()
    except Exception:
        log.exception("could not write query log")
        await session.rollback()
