from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.config import Settings
from documind.db.models import Chunk, Document
from documind.ingestion.embedder import Embedder
from documind.retrieval.keyword import KeywordOperator, keyword_search
from documind.retrieval.rrf import reciprocal_rank_fusion
from documind.retrieval.types import EmbeddingModelMismatch, SearchHit, SearchQuery
from documind.retrieval.vector import vector_search


class Retriever:
    """Finds the chunks most relevant to a question. No FastAPI code, so it can be tested alone.

    vector:  cosine similarity over embeddings (meaning, paraphrases)
    keyword: Postgres full-text search (exact words, names, codes like E-4012)
    hybrid:  both, merged with Reciprocal Rank Fusion
    """

    def __init__(self, embedder: Embedder, settings: Settings) -> None:
        self.embedder = embedder
        self.settings = settings

    async def search(self, session: AsyncSession, q: SearchQuery) -> list[SearchHit]:
        await self._check_model(session, q)
        # Embedded in every mode: keyword hits also report cosine similarity, so the
        # refusal threshold means the same thing whatever the mode.
        query_vector = await self.embedder.embed_query(q.query)
        candidates = max(q.top_k, self.settings.search_candidates)

        if q.mode == "vector":
            hits = await self._vector(session, q, query_vector, candidates)
        elif q.mode == "keyword":
            hits = await self._keyword(session, q, query_vector, candidates, self.settings.keyword_operator)
        else:
            vector_hits = await self._vector(session, q, query_vector, candidates)
            keyword_hits = await self._keyword(
                session, q, query_vector, candidates, self.settings.hybrid_keyword_operator
            )
            hits = fuse(vector_hits, keyword_hits)
        return hits[: q.top_k]

    async def _vector(self, session: AsyncSession, q: SearchQuery, vec: list[float], n: int) -> list[SearchHit]:
        return await vector_search(
            session, q, vec, self.embedder.model, limit=n, ef_search=self.settings.hnsw_ef_search
        )

    async def _keyword(
        self, session: AsyncSession, q: SearchQuery, vec: list[float], n: int, operator: KeywordOperator
    ) -> list[SearchHit]:
        return await keyword_search(session, q, vec, self.embedder.model, limit=n, operator=operator)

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


def fuse(*rankings: list[SearchHit]) -> list[SearchHit]:
    """RRF over hit lists; each fused hit's score becomes its RRF score."""
    by_id: dict[object, SearchHit] = {}
    for ranking in rankings:
        for hit in ranking:
            by_id.setdefault(hit.chunk_id, hit)
    fused = reciprocal_rank_fusion([[h.chunk_id for h in r] for r in rankings])
    out = []
    for chunk_id, score in fused:
        hit = by_id[chunk_id]
        out.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                chunk_index=hit.chunk_index,
                content=hit.content,
                score=score,
                page=hit.page,
                heading_path=hit.heading_path,
                similarity=hit.similarity,
            )
        )
    return out
