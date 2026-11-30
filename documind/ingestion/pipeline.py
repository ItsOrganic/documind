import os
from pathlib import Path

from documind.ingestion.chunkers import Chunker, get_chunker
from documind.ingestion.cleaner import clean
from documind.ingestion.errors import ExtractionError
from documind.ingestion.extractors import get_extractor
from documind.ingestion.types import Chunk

# built on import so a bad setting stops the app at startup, not on the first upload
DEFAULT_CHUNKER = get_chunker(
    os.getenv("CHUNK_STRATEGY", "structure"),
    int(os.getenv("CHUNK_SIZE", "300")),
    int(os.getenv("CHUNK_OVERLAP", "50")),
)


def ingest(path: Path, source_type: str, chunker: Chunker = DEFAULT_CHUNKER) -> list[Chunk]:
    """Extract, clean and chunk one file. Synchronous CPU work; don't call it directly from async code."""
    blocks = clean(get_extractor(source_type).extract(path))
    if not blocks:
        raise ExtractionError("document has no text left after cleaning")
    return chunker.chunk(blocks)
