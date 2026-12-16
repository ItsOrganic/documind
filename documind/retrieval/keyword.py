from typing import Literal

from sqlalchemy import Text, cast, func, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models import Chunk, Document
from documind.retrieval.filters import chunk_filters, split_heading_path
from documind.retrieval.types import SearchHit, SearchQuery

KeywordOperator = Literal["and", "or"]


async def keyword_search(
    session: AsyncSession,
    q: SearchQuery,
    query_vector: list[float],
    embedding_model: str,
    limit: int,
    operator: KeywordOperator = "or",
) -> list[SearchHit]:
    """Postgres full-text search: websearch_to_tsquery + ts_rank_cd over the GIN index.

    websearch_to_tsquery understands quotes and minus signs like a search box, and
    joins plain words with AND. A natural-language question ("how long are snapshots
    kept") rarely has every word in one chunk, so with operator="or" the ANDs are
    turned into ORs and ranking does the work: ts_rank_cd scores chunks with more
    (and closer) matching terms higher.

    The query vector is used only to report cosine similarity for the refusal check.
    """
    tsquery = func.websearch_to_tsquery(literal_column("'english'"), q.query)
    if operator == "or":
        # 'simple', not 'english': the lexemes are already stemmed, don't stem them twice
        tsquery = func.to_tsquery(literal_column("'simple'"), func.replace(cast(tsquery, Text), " & ", " | "))

    rank = func.ts_rank_cd(Chunk.tsv, tsquery).label("rank")
    similarity = (1.0 - Chunk.embedding.cosine_distance(query_vector)).label("similarity")
    stmt = (
        select(Chunk, Document.title, rank, similarity)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.tsv.op("@@")(tsquery), Chunk.embedding_model == embedding_model, *chunk_filters(q))
        .order_by(rank.desc(), Chunk.id)
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [
        SearchHit(
            chunk_id=row[0].id,
            document_id=row[0].document_id,
            document_title=row[1],
            chunk_index=row[0].chunk_index,
            content=row[0].content,
            score=float(row[2]),
            page=row[0].page,
            heading_path=split_heading_path(row[0].heading_path),
            similarity=float(row[3]),
        )
        for row in rows
    ]
