from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import UUID

SearchMode = Literal["vector", "keyword", "hybrid"]


@dataclass
class SearchQuery:
    query: str
    collection_id: UUID
    top_k: int = 5
    mode: SearchMode = "vector"
    rerank: bool = False
    document_id: UUID | None = None
    uploaded_after: datetime | None = None
    uploaded_before: datetime | None = None


@dataclass
class SearchHit:
    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index: int
    content: str
    score: float
    page: int | None
    heading_path: list[str] = field(default_factory=list)


class EmbeddingModelMismatch(Exception):
    """Chunks in the collection were embedded with a different model than the query would be."""
