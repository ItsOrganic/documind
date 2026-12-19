import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from documind.api.deps import AnswerServiceDep, SessionDep, SettingsDep
from documind.api.schemas import AskRequest, AskResponse, CitationOut, SourceOut
from documind.llm.rag import AskQuery, citation_payload
from documind.llm.structured import StructuredOutputError
from documind.observability.querylog import record_query
from documind.retrieval.types import EmbeddingModelMismatch

router = APIRouter(tags=["ask"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.post("/ask")
async def ask(
    body: AskRequest, session: SessionDep, service: AnswerServiceDep, settings: SettingsDep
) -> AskResponse:
    query = AskQuery(**body.model_dump())
    try:
        result = await service.ask(session, query)
    except EmbeddingModelMismatch as e:
        raise HTTPException(status_code=409, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except StructuredOutputError as e:
        await record_query(
            session, settings, endpoint="/ask", q=query, retrieved=service.last_retrieved, cited_ids=[],
            refused=False, refusal_reason=None, model=settings.llm_model, prompt_tokens=0,
            completion_tokens=0, invalid_citations=0, timings_ms={}, error=str(e)[:1000],
        )
        raise HTTPException(status_code=502, detail=f"model returned an invalid answer twice: {e}")

    await record_query(
        session, settings, endpoint="/ask", q=query, retrieved=service.last_retrieved,
        cited_ids=[c.chunk_id for c in result.citations], refused=result.refused,
        refusal_reason=result.refusal_reason, model=result.model, prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens, invalid_citations=len(result.invalid_citations),
        timings_ms=result.timings_ms,
    )
    by_label = {c.label: c for c in result.context}
    return AskResponse(
        answer=result.text,
        citations=[CitationOut(**citation_payload(c, by_label[c.label])) for c in result.citations],
        confidence=result.confidence,
        refused=result.refused,
        refusal_reason=result.refusal_reason,
        invalid_citations=result.invalid_citations,
        best_score=result.best_score,
        sources=[SourceOut.from_context(c) for c in result.context],
        model=result.model,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        timings_ms=result.timings_ms,
    )


@router.post("/ask/stream")
async def ask_stream(
    body: AskRequest, session: SessionDep, service: AnswerServiceDep, settings: SettingsDep
) -> StreamingResponse:
    query = AskQuery(**body.model_dump())

    async def events() -> AsyncIterator[str]:
        try:
            async for event, data in service.stream(session, query):
                if event == "done":
                    await _log_stream(data)
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
        except (EmbeddingModelMismatch, NotImplementedError) as e:
            # headers are already sent, so errors travel as an event, not a status code
            yield f"event: error\ndata: {json.dumps({'detail': str(e)})}\n\n"

    async def _log_stream(done: dict[str, Any]) -> None:
        await record_query(
            session, settings, endpoint="/ask/stream", q=query, retrieved=service.last_retrieved,
            cited_ids=[UUID(i) for i in done.get("cited_chunk_ids", [])], refused=done["refused"],
            refusal_reason=done.get("refusal_reason") or ("model" if done["refused"] else None),
            model=done.get("model"), prompt_tokens=done.get("prompt_tokens") or 0,
            completion_tokens=done.get("completion_tokens") or 0,
            invalid_citations=len(done["invalid_citations"]), timings_ms=done["timings_ms"],
        )

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)
