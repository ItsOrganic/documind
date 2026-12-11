import asyncio
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models import Chunk, Document, DocumentStatus
from documind.ingestion.chunkers import Chunker
from documind.ingestion.embedder import Embedder, embedding_text
from documind.ingestion.pipeline import DEFAULT_CHUNKER, ingest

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
    """Extract, chunk, embed and store one document.

    The old chunks are replaced and the document marked indexed in one transaction,
    so a search never sees half a document. Raises on failure without committing.
    """
    start = time.perf_counter()
    document = await session.get(Document, document_id)
    if document is None:
        raise LookupError(f"document {document_id} not found")

    # parsing a PDF is CPU work: run it in a thread so the event loop keeps serving requests
    chunks = await asyncio.to_thread(ingest, Path(document.storage_path), document.source_type, chunker)
    vectors = await embedder.embed_documents(
        [embedding_text(c.content, c.heading_path) for c in chunks]
    )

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
        embedded_count=len(chunks),
        skipped_unchanged=0,
        duration_ms=round((time.perf_counter() - start) * 1000),
    )
