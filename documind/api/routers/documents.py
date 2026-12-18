import hashlib
from pathlib import Path
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, HTTPException, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from documind.api.deps import EmbedderDep, SessionDep, SettingsDep, StreamsDep
from documind.api.schemas import DocumentOut, UploadResponse
from documind.config import get_settings
from documind.db.models import Collection, Document, DocumentStatus
from documind.ingestion.detect import SNIFF_BYTES, detect_file_type
from documind.ingestion.errors import ExtractionError, UnsupportedFileType
from documind.ingestion.events import DOCUMENT_UPLOADED, publish, uploaded_event
from documind.ingestion.indexer import index_document

WRITE_CHUNK_BYTES = 1024 * 1024

_settings = get_settings()
UPLOAD_DIR = _settings.upload_dir
MAX_UPLOAD_BYTES = _settings.max_upload_mb * 1024 * 1024

router = APIRouter(tags=["documents"])


class FileTooLarge(Exception):
    pass


@router.post("/collections/{collection_id}/documents", status_code=202)
async def upload_document(
    collection_id: UUID,
    file: UploadFile,
    response: Response,
    session: SessionDep,
    embedder: EmbedderDep,
    streams: StreamsDep,
    settings: SettingsDep,
) -> UploadResponse:
    """Save the file and queue it for indexing; returns 202 before any parsing happens.

    Idempotent: the same bytes again return the existing document (200, duplicate=true).
    A different file under an existing name replaces that document's content, and the
    worker then re-embeds only the chunks whose text changed.
    """
    if await session.get(Collection, collection_id) is None:
        raise HTTPException(status_code=404, detail="collection not found")

    filename = file.filename or ""
    head = await file.read(SNIFF_BYTES)
    try:
        kind = detect_file_type(filename, head)
    except UnsupportedFileType as e:
        raise HTTPException(status_code=415, detail=str(e))

    # never use the client's filename on disk; it may contain "../"
    path = UPLOAD_DIR / f"{uuid4()}{Path(filename).suffix.lower()}"
    await file.seek(0)  # the sniff above moved the read position past the first 4 KB
    try:
        size, sha256 = await _save_upload(file, path)
    except FileTooLarge:
        raise HTTPException(
            status_code=413,
            detail=f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    title = filename or path.name
    duplicate = await session.scalar(
        select(Document).where(
            Document.collection_id == collection_id,
            Document.file_sha256 == sha256,
            Document.status != DocumentStatus.FAILED,
        )
    )
    if duplicate is not None:
        await anyio.Path(path).unlink(missing_ok=True)
        response.status_code = 200
        return _response(duplicate, filename, duplicate=True)

    document = await session.scalar(
        select(Document).where(Document.collection_id == collection_id, Document.title == title)
    )
    old_path: str | None = None
    created = document is None
    if document is None:
        document = Document(collection_id=collection_id, title=title)
        session.add(document)
    else:
        old_path = document.storage_path  # new version of a known file name
    document.source_type = kind
    document.file_sha256 = sha256
    document.storage_path = str(path)
    document.size_bytes = size
    document.status = DocumentStatus.UPLOADED
    document.error = None
    try:
        await session.commit()
    except IntegrityError:
        # another request created the same file name at the same moment
        await session.rollback()
        await anyio.Path(path).unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail="a document with this name is being uploaded")
    if old_path and old_path != str(path):
        await anyio.Path(old_path).unlink(missing_ok=True)

    if settings.ingest_mode == "inline":
        try:
            await index_document(session, document.id, embedder)
        except ExtractionError as e:
            await session.rollback()
            if created:
                await session.delete(document)
                await session.commit()
                await anyio.Path(path).unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(e))
        await session.refresh(document)
    else:
        await publish(
            streams,
            settings.ingest_stream,
            DOCUMENT_UPLOADED,
            uploaded_event(str(document.id), str(collection_id), str(path), kind),
        )
    return _response(document, filename, duplicate=False)


def _response(document: Document, filename: str, duplicate: bool) -> UploadResponse:
    return UploadResponse(
        document_id=document.id,
        collection_id=document.collection_id,
        filename=filename,
        kind=document.source_type,
        size_bytes=document.size_bytes,
        sha256=document.file_sha256,
        status=document.status,
        chunk_count=document.chunk_count,
        duplicate=duplicate,
    )


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, session: SessionDep) -> DocumentOut:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocumentOut.model_validate(document, from_attributes=True)


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: UUID, session: SessionDep) -> Response:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    path = document.storage_path
    await session.delete(document)  # chunks go with it: ON DELETE CASCADE
    await session.commit()
    await anyio.Path(path).unlink(missing_ok=True)
    return Response(status_code=204)


async def _save_upload(file: UploadFile, path: Path) -> tuple[int, str]:
    """Stream the upload to disk, hashing as it goes. Removes the partial file on failure."""
    await anyio.Path(path.parent).mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    try:
        async with await anyio.open_file(path, "wb") as out:
            while chunk := await file.read(WRITE_CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise FileTooLarge
                digest.update(chunk)
                await out.write(chunk)
    except BaseException:
        await anyio.Path(path).unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()
