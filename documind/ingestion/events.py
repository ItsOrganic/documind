"""Events on Redis Streams. Each stream entry has two fields: `type` and `data` (JSON)."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from documind.ingestion.streams import Streams

DOCUMENT_UPLOADED = "document.uploaded"
DOCUMENT_INDEXED = "document.indexed"
DOCUMENT_FAILED = "document.failed"

# Keep about this many entries in the events stream. The ingest stream is never
# trimmed: trimming could delete work nobody has done yet.
EVENTS_MAXLEN = 10_000


@dataclass
class DocumentUploaded:
    document_id: str
    collection_id: str
    storage_path: str
    source_type: str
    uploaded_at: str


@dataclass
class DocumentIndexed:
    document_id: str
    chunk_count: int
    embedded_count: int
    skipped_unchanged: int
    duration_ms: int


@dataclass
class DocumentFailed:
    document_id: str
    error: str
    attempts: int


def encode(event_type: str, payload: Any) -> dict[str, str]:
    return {"type": event_type, "data": json.dumps(asdict(payload))}


def decode(fields: dict[str, str]) -> tuple[str, dict[str, Any]]:
    return fields["type"], json.loads(fields["data"])


async def publish(streams: Streams, stream: str, event_type: str, payload: Any, maxlen: int | None = None) -> str:
    return await streams.add(stream, encode(event_type, payload), maxlen=maxlen)


def uploaded_event(document_id: str, collection_id: str, storage_path: str, source_type: str) -> DocumentUploaded:
    return DocumentUploaded(
        document_id=document_id,
        collection_id=collection_id,
        storage_path=storage_path,
        source_type=source_type,
        uploaded_at=datetime.now().isoformat(),
    )
