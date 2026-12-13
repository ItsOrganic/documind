from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models import Chunk, Document
from documind.retrieval.filters import chunk_filters, split_heading_path
from documind.retrieval.types import SearchHit, SearchQuery


async def vector_search(
    session: AsyncSession,
    q: SearchQuery,
    query_vector: list[float],
    embedding_model: str,
    limit: int,
    ef_search: int = 100,
) -> list[SearchHit]:
    """Nearest chunks by cosine distance, using the HNSW index.

    HNSW is approximate: it walks a graph and checks about `ef_search` candidates instead
    of every row. Filters (collection, document) are applied to those candidates, so a
    small collection inside a big table could come back short; iterative_scan makes
    pgvector keep walking until it has `limit` rows that pass the filters.
    """
    # SET can't take bind parameters; ef_search is an int from config, not user input
    await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_search)}"))
    await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))

    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    stmt = (
        select(Chunk, Document.title, distance)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.embedding_model == embedding_model, *chunk_filters(q))
        .order_by(distance)
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()

    hits = [
        SearchHit(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_title=title,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            score=1.0 - float(dist),  # cosine similarity, higher is better
            page=chunk.page,
            heading_path=split_heading_path(chunk.heading_path),
            similarity=1.0 - float(dist),
        )
        for chunk, title, dist in rows
    ]
    # relaxed_order can return rows slightly out of order; sort them back
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits
