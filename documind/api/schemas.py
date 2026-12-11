from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    owner_id: str | None = None


class CollectionOut(BaseModel):
    id: UUID
    name: str
    owner_id: str | None
    created_at: datetime


class UploadResponse(BaseModel):
    document_id: UUID
    collection_id: UUID
    filename: str
    kind: str
    size_bytes: int
    sha256: str
    status: str
    chunk_count: int | None


class DocumentOut(BaseModel):
    id: UUID
    collection_id: UUID
    title: str
    source_type: str
    file_sha256: str
    status: str
    error: str | None
    chunk_count: int | None
    created_at: datetime
    indexed_at: datetime | None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    collection_id: UUID
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["vector", "keyword", "hybrid"] = "vector"
    rerank: bool = False
    document_id: UUID | None = None
    uploaded_after: datetime | None = None
    uploaded_before: datetime | None = None


class SearchResult(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index: int
    content: str
    score: float
    page: int | None
    heading_path: list[str]


class SearchResponse(BaseModel):
    results: list[SearchResult]
