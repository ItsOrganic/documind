import hashlib
import os
from pathlib import Path
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from documind.api.schemas import UploadResponse
from documind.ingestion.detect import SNIFF_BYTES, detect_file_type
from documind.ingestion.errors import ExtractionError, UnsupportedFileType
from documind.ingestion.pipeline import ingest

WRITE_CHUNK_BYTES = 1024 * 1024

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "storage/uploads"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024

router = APIRouter(tags=["documents"])


class FileTooLarge(Exception):
    pass


@router.post("/collections/{collection_id}/documents", status_code=202)
async def upload_document(collection_id: UUID, file: UploadFile) -> UploadResponse:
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

    # PDF parsing and tokenizing are CPU work; on the event loop they would freeze every other request
    try:
        chunks = await run_in_threadpool(ingest, path, kind)
    except ExtractionError as e:
        await anyio.Path(path).unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(e))

    return UploadResponse(
        document_id=document_id,
        collection_id=collection_id,
        filename=filename,
        kind=kind,
        size_bytes=size,
        sha256=sha256,
        chunk_count=len(chunks),
    )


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
