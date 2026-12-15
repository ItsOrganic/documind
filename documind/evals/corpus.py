"""The eval corpus is indexed into its own collection, one per chunking config and
embedding model, so experiments never touch user data and can be reused between runs."""

import hashlib
import logging
import shutil
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.config import Settings
from documind.db.models import Collection, Document, DocumentStatus
from documind.evals.config import ChunkingConfig
from documind.evals.dataset_io import CORPUS_DIR
from documind.ingestion.chunkers import get_chunker
from documind.ingestion.detect import detect_file_type
from documind.ingestion.embedder import Embedder
from documind.ingestion.indexer import index_document

log = logging.getLogger("documind.evals")


def collection_name(chunking: ChunkingConfig, embedding_model: str) -> str:
    return f"eval:{chunking.strategy}-{chunking.size}-{chunking.overlap}:{embedding_model}"


async def ensure_corpus(
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    chunking: ChunkingConfig,
    settings: Settings,
) -> tuple[UUID, dict[str, UUID]]:
    """Index every corpus file that isn't indexed yet (or whose bytes changed).

    Returns the collection ID and a map of file name to document ID.
    """
    chunker = get_chunker(chunking.strategy, chunking.size, chunking.overlap)
    name = collection_name(chunking, embedder.model)
    files = sorted(
        p
        for p in CORPUS_DIR.iterdir()
        if p.suffix in {".pdf", ".md", ".html", ".txt"} and p.name != "README.md"
    )

    async with sessionmaker() as session:
        collection = await session.scalar(select(Collection).where(Collection.name == name))
        if collection is None:
            collection = Collection(name=name, owner_id="evals")
            session.add(collection)
            await session.commit()
        existing = {
            d.title: d
            for d in await session.scalars(
                select(Document).where(Document.collection_id == collection.id)
            )
        }

        # documents removed from the corpus must not be searched any more
        for title in existing.keys() - {p.name for p in files}:
            await session.delete(existing.pop(title))
        await session.commit()

        documents: dict[str, UUID] = {}
        for path in files:
            data = path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            doc = existing.get(path.name)
            if doc and doc.file_sha256 == sha and doc.status == DocumentStatus.INDEXED:
                documents[path.name] = doc.id
                continue
            if doc is not None:
                await session.delete(doc)
                await session.commit()
            # copy, so deleting the eval document can never delete a corpus file
            target = settings.upload_dir / "evals" / f"{sha[:16]}{path.suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            doc = Document(
                collection_id=collection.id,
                title=path.name,
                source_type=detect_file_type(path.name, data[:4096]),
                file_sha256=sha,
                storage_path=str(target),
                size_bytes=len(data),
                status=DocumentStatus.INDEXING,
            )
            session.add(doc)
            await session.commit()
            result = await index_document(session, doc.id, embedder, chunker)
            log.info("indexed %s: %d chunks in %d ms", path.name, result.chunk_count, result.duration_ms)
            documents[path.name] = doc.id
        return collection.id, documents
