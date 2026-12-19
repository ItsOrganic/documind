import asyncio
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models import Chunk, Document, DocumentStatus
from documind.ingestion.chunkers import Chunker
from documind.ingestion.embedder import Embedder, embedding_text
from documind.ingestion.pipeline import DEFAULT_CHUNKER, ingest
from documind.ingestion.types import Chunk as IngestedChunk
from documind.observability.tracing import stage

HEADING_SEPARATOR = " > "


@dataclass
class IndexResult:
    chunk_count: int
    embedded_count: int
    skipped_unchanged: int
    duration_ms: int


async def index_document(
    session: AsyncSession,
    document_id: UUID,
    embedder: Embedder,
    chunker: Chunker = DEFAULT_CHUNKER,
) -> IndexResult:
    """Extract, chunk, embed and store one document. Safe to run again (idempotent).

    Chunks whose content_hash already exists for this document (same embedding model)
    reuse the stored vector, so re-indexing an edited file only embeds what changed.
    The old chunks are replaced and the document marked indexed in one transaction, so
    a search never sees half a document, and a worker killed half-way leaves the old
    state intact. Raises on failure without committing.
    """
    start = time.perf_counter()
    document = await session.get(Document, document_id)
    if document is None:
        raise LookupError(f"document {document_id} not found")

    # parsing a PDF is CPU work: run it in a thread so the event loop keeps serving requests
    with stage("extract_chunk", source_type=document.source_type):
        chunks = await asyncio.to_thread(ingest, Path(document.storage_path), document.source_type, chunker)

    # Reuse key: content hash plus heading path, because the heading path is embedded too.
    rows = await session.execute(
        select(Chunk.content_hash, Chunk.heading_path, Chunk.embedding).where(
            Chunk.document_id == document_id, Chunk.embedding_model == embedder.model
        )
    )
    existing = {(r.content_hash, r.heading_path): r.embedding for r in rows}

    def key(c: IngestedChunk) -> tuple[str, str | None]:
        return (c.content_hash, HEADING_SEPARATOR.join(c.heading_path) or None)

    to_embed = list({key(c): c for c in chunks if key(c) not in existing}.values())
    with stage("embed_documents", chunks=len(to_embed)):
        fresh = await embedder.embed_documents([embedding_text(c.content, c.heading_path) for c in to_embed])
    vectors_by_key = {**existing, **{key(c): v for c, v in zip(to_embed, fresh, strict=True)}}
    vectors = [vectors_by_key[key(c)] for c in chunks]

    await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    session.add_all(
        Chunk(
            document_id=document_id,
            chunk_index=c.index,
            content=c.content,
            content_hash=c.content_hash,
            token_count=c.token_count,
            page=c.page,
            heading_path=HEADING_SEPARATOR.join(c.heading_path) or None,
            embedding=vector,
            embedding_model=embedder.model,
        )
        for c, vector in zip(chunks, vectors, strict=True)
    )
    document.status = DocumentStatus.INDEXED
    document.chunk_count = len(chunks)
    document.error = None
    document.indexed_at = datetime.now()
    await session.commit()

    return IndexResult(
        chunk_count=len(chunks),
        embedded_count=len(to_embed),
        skipped_unchanged=len(chunks) - len(to_embed),  # includes duplicates within the file
        duration_ms=round((time.perf_counter() - start) * 1000),
    )
