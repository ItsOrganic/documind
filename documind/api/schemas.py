from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from documind.llm.prompts import ContextChunk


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
    duplicate: bool = False  # the same bytes were already uploaded; nothing was queued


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
    similarity: float | None


class SearchResponse(BaseModel):
    results: list[SearchResult]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    collection_id: UUID
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] = "vector"
    rerank: bool = False
    document_id: UUID | None = None


class SourceOut(BaseModel):
    label: str
    chunk_id: UUID
    document_id: UUID
    document_title: str
    page: int | None
    heading_path: list[str]
    score: float
    content: str

    @classmethod
    def from_context(cls, c: ContextChunk) -> SourceOut:
        h = c.hit
        return cls(
            label=c.label,
            chunk_id=h.chunk_id,
            document_id=h.document_id,
            document_title=h.document_title,
            page=h.page,
            heading_path=h.heading_path,
            score=h.score,
            content=h.content,
        )


class CitationOut(BaseModel):
    label: str
    chunk_id: UUID
    quote: str
    quote_found: bool
    document_id: UUID
    document_title: str
    page: int | None
    heading_path: list[str]
    content: str  # the cited chunk's text, so a UI can show it on click


class AskResponse(BaseModel):
    """The spec's Answer schema (answer, citations, confidence, refused) plus debugging fields."""

    answer: str
    citations: list[CitationOut]
    confidence: Literal["high", "medium", "low"]
    refused: bool
    refusal_reason: str | None
    invalid_citations: list[str]
    best_score: float | None
    sources: list[SourceOut]
    model: str | None
    prompt_tokens: int
    completion_tokens: int
    timings_ms: dict[str, int]
