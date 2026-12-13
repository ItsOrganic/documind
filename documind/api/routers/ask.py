import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from documind.api.deps import AnswerServiceDep, SessionDep
from documind.api.schemas import AskRequest, AskResponse, CitationOut, SourceOut
from documind.llm.rag import AskQuery, citation_payload
from documind.llm.structured import StructuredOutputError
from documind.retrieval.types import EmbeddingModelMismatch

router = APIRouter(tags=["ask"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.post("/ask")
async def ask(body: AskRequest, session: SessionDep, service: AnswerServiceDep) -> AskResponse:
    try:
        result = await service.ask(session, AskQuery(**body.model_dump()))
    except EmbeddingModelMismatch as e:
        raise HTTPException(status_code=409, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except StructuredOutputError as e:
        raise HTTPException(status_code=502, detail=f"model returned an invalid answer twice: {e}")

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
async def ask_stream(body: AskRequest, session: SessionDep, service: AnswerServiceDep) -> StreamingResponse:
    query = AskQuery(**body.model_dump())

    async def events() -> AsyncIterator[str]:
        try:
            async for event, data in service.stream(session, query):
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
        except (EmbeddingModelMismatch, NotImplementedError) as e:
            # headers are already sent, so errors travel as an event, not a status code
            yield f"event: error\ndata: {json.dumps({'detail': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)
