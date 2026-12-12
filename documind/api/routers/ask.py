from fastapi import APIRouter, HTTPException

from documind.api.deps import AnswerServiceDep, SessionDep
from documind.api.schemas import AskRequest, AskResponse, SourceOut
from documind.llm.rag import AskQuery
from documind.retrieval.types import EmbeddingModelMismatch

router = APIRouter(tags=["ask"])


@router.post("/ask")
async def ask(body: AskRequest, session: SessionDep, service: AnswerServiceDep) -> AskResponse:
    try:
        result = await service.ask(session, AskQuery(**body.model_dump()))
    except EmbeddingModelMismatch as e:
        raise HTTPException(status_code=409, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))

    completion = result.completion
    return AskResponse(
        answer=result.text,
        sources=[SourceOut.from_context(c) for c in result.context],
        model=completion.model if completion else None,
        prompt_tokens=completion.prompt_tokens if completion else None,
        completion_tokens=completion.completion_tokens if completion else None,
    )
