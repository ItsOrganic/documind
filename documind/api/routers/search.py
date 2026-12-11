from dataclasses import asdict

from fastapi import APIRouter, HTTPException

from documind.api.deps import RetrieverDep, SessionDep
from documind.api.schemas import SearchRequest, SearchResponse, SearchResult
from documind.retrieval.types import EmbeddingModelMismatch, SearchQuery

router = APIRouter(tags=["search"])


@router.post("/search")
async def search(body: SearchRequest, session: SessionDep, retriever: RetrieverDep) -> SearchResponse:
    try:
        hits = await retriever.search(session, SearchQuery(**body.model_dump()))
    except EmbeddingModelMismatch as e:
        raise HTTPException(status_code=409, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    return SearchResponse(results=[SearchResult(**asdict(h)) for h in hits])
