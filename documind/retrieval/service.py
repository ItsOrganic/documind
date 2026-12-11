from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.config import Settings
from documind.db.models import Chunk, Document
from documind.ingestion.embedder import Embedder
from documind.retrieval.types import EmbeddingModelMismatch, SearchHit, SearchQuery
from documind.retrieval.vector import vector_search


class Retriever:
    """Finds the chunks most relevant to a question. No FastAPI code, so it can be tested alone."""

    def __init__(self, embedder: Embedder, settings: Settings) -> None:
        self.embedder = embedder
        self.settings = settings

    async def search(self, session: AsyncSession, q: SearchQuery) -> list[SearchHit]:
        if q.mode != "vector":
            raise NotImplementedError(f"search mode {q.mode!r} is not available yet")
        await self._check_model(session, q)
        query_vector = await self.embedder.embed_query(q.query)
        hits = await vector_search(
            session,
            q,
            query_vector,
            self.embedder.model,
            limit=max(q.top_k, self.settings.search_candidates),
            ef_search=self.settings.hnsw_ef_search,
        )
        return hits[: q.top_k]

    async def _check_model(self, session: AsyncSession, q: SearchQuery) -> None:
        """Vectors from two models live in different spaces; comparing them gives nonsense scores."""
        stmt = select(
            exists()
            .where(Chunk.document_id == Document.id)
            .where(Document.collection_id == q.collection_id)
            .where(Chunk.embedding_model != self.embedder.model)
        )
        if await session.scalar(stmt):
            raise EmbeddingModelMismatch(
                f"collection {q.collection_id} has chunks embedded with another model than "
                f"{self.embedder.model!r}; re-index it before searching"
            )
