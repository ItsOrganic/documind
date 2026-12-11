import hashlib
from pathlib import Path
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, HTTPException, Response, UploadFile

from documind.api.deps import EmbedderDep, SessionDep
from documind.api.schemas import DocumentOut, UploadResponse
from documind.config import get_settings
from documind.db.models import Collection, Document, DocumentStatus
from documind.ingestion.detect import SNIFF_BYTES, detect_file_type
from documind.ingestion.errors import ExtractionError, UnsupportedFileType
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
    collection_id: UUID, file: UploadFile, session: SessionDep, embedder: EmbedderDep
) -> UploadResponse:
    if await session.get(Collection, collection_id) is None:
        raise HTTPException(status_code=404, detail="collection not found")

    filename = file.filename or ""
    head = await file.read(SNIFF_BYTES)

    try:
        kind = detect_file_type(filename, head)
    except UnsupportedFileType as e:
        raise HTTPException(status_code=415, detail=str(e))

    document_id = uuid4()
    # never use the client's filename on disk; it may contain "../"
    path = UPLOAD_DIR / f"{document_id}{Path(filename).suffix.lower()}"

    await file.seek(0)  # the sniff above moved the read position past the first 4 KB
    try:
        size, sha256 = await _save_upload(file, path)
    except FileTooLarge:
        raise HTTPException(
            status_code=413,
            detail=f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    document = Document(
        id=document_id,
        collection_id=collection_id,
        title=filename or path.name,
        source_type=kind,
        file_sha256=sha256,
        storage_path=str(path),
        size_bytes=size,
        status=DocumentStatus.INDEXING,
    )
    session.add(document)
    await session.commit()

    try:
        result = await index_document(session, document_id, embedder)
    except ExtractionError as e:
        await session.rollback()
        await session.delete(document)
        await session.commit()
        await anyio.Path(path).unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(e))

    return UploadResponse(
        document_id=document_id,
        collection_id=collection_id,
        filename=filename,
        kind=kind,
        size_bytes=size,
        sha256=sha256,
        status=DocumentStatus.INDEXED,
        chunk_count=result.chunk_count,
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
