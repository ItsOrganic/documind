from sqlalchemy import ColumnElement

from documind.db.models import Chunk, Document
from documind.retrieval.types import SearchQuery


def chunk_filters(q: SearchQuery) -> list[ColumnElement[bool]]:
    """WHERE conditions shared by every search mode. Expects chunks joined to documents."""
    conditions = [Document.collection_id == q.collection_id]
    if q.document_id is not None:
        conditions.append(Chunk.document_id == q.document_id)
    if q.uploaded_after is not None:
        conditions.append(Document.created_at >= q.uploaded_after)
    if q.uploaded_before is not None:
        conditions.append(Document.created_at < q.uploaded_before)
    return conditions


def split_heading_path(value: str | None) -> list[str]:
    return value.split(" > ") if value else []
