"""Ingestion worker: consumes document.uploaded from Redis Streams.

Delivery is at-least-once: a message stays in the group's pending list until XACK, so a
worker that dies mid-job leaves it there and another worker (or this one after a
restart) picks it up again. That means a job can run twice, so the handler must be
idempotent: indexing replaces the document's chunks in one transaction and reuses
embeddings of unchanged chunks, so running it twice gives the same result.

    python -m documind.ingestion.worker
"""

import asyncio
import logging
import os
import signal
import socket
from typing import Any
from uuid import UUID

from prometheus_client import start_http_server
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.config import Settings, get_settings
from documind.db.models import Document, DocumentStatus
from documind.db.session import make_engine, make_sessionmaker
from documind.ingestion.embedder import Embedder, OpenAIEmbedder
from documind.ingestion.errors import ExtractionError, UnsupportedFileType
from documind.ingestion.events import (
    DOCUMENT_FAILED,
    DOCUMENT_INDEXED,
    DOCUMENT_UPLOADED,
    EVENTS_MAXLEN,
    DocumentFailed,
    DocumentIndexed,
    decode,
    publish,
)
from documind.ingestion.indexer import index_document
from documind.ingestion.streams import Message, Streams
from documind.observability.log import setup_logging
from documind.observability.metrics import CHUNKS_EMBEDDED, DOCUMENTS_INDEXED
from documind.observability.tracing import setup_tracing, stage

log = logging.getLogger("documind.worker")

# Errors that will fail the same way every time: retrying them only delays the answer.
PERMANENT_ERRORS = (ExtractionError, UnsupportedFileType, FileNotFoundError)



class IngestionWorker:
    def __init__(
        self,
        streams: Streams,
        sessionmaker: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        settings: Settings,
        name: str | None = None,
    ) -> None:
        self.streams = streams
        self.sessionmaker = sessionmaker
        self.embedder = embedder
        self.settings = settings
        # A stable name lets a restarted worker find its own unfinished messages at once.
        self.name = name or settings.worker_name or socket.gethostname()
        self.stream = settings.ingest_stream
        self.group = settings.worker_group
        self._stopping = False

    async def ensure_group(self) -> None:
        # Starts from the beginning of the stream, so uploads made before the first
        # worker ever started are not skipped.
        await self.streams.ensure_group(self.stream, self.group)

    def stop(self) -> None:
        self._stopping = True

    async def run(self) -> None:
        await self.ensure_group()
        log.info("worker %s listening on %s (group %s)", self.name, self.stream, self.group)
        # First, our own messages that were delivered but never acknowledged (we crashed).
        await self.process_batch(await self._read("0"))
        while not self._stopping:
            await self.process_batch(await self.reclaim())
            await self.process_batch(await self._read(">", block=self.settings.worker_block_ms))
        log.info("worker %s stopped", self.name)

    async def _read(self, start: str, block: int | None = None) -> list[Message]:
        """start=">" reads new messages; start="0" re-reads this consumer's pending ones."""
        # count=1: take one job at a time and leave the rest in Redis for other workers.
        # The stream is the buffer; that is the back-pressure.
        return await self.streams.read_group(self.stream, self.group, self.name, start, count=1, block=block)

    async def reclaim(self) -> list[Message]:
        """Take over messages another consumer has held too long (it probably crashed)."""
        return await self.streams.autoclaim(
            self.stream, self.group, self.name, self.settings.worker_claim_idle_ms, count=10
        )

    async def process_batch(self, messages: list[Message]) -> None:
        for message_id, fields in messages:
            await self.handle(message_id, fields)

    async def delivery_count(self, message_id: str) -> int:
        return await self.streams.delivery_count(self.stream, self.group, message_id)

    async def handle(self, message_id: str, fields: dict[str, str]) -> None:
        event_type, data = decode(fields)
        if event_type != DOCUMENT_UPLOADED:
            log.warning("ignoring %s event %s", event_type, message_id)
            await self.streams.ack(self.stream, self.group, message_id)
            return
        document_id = UUID(data["document_id"])

        attempts = await self.delivery_count(message_id)
        if attempts > self.settings.worker_max_deliveries:
            await self.dead_letter(message_id, fields, data, f"failed {attempts - 1} times", attempts)
            return

        try:
            async with self.sessionmaker() as session:
                document = await session.get(Document, document_id)
                if document is None:  # deleted before we got to it
                    await self.streams.ack(self.stream, self.group, message_id)
                    return
                document.status = DocumentStatus.INDEXING
                await session.commit()
                with stage("index_document", document_id=str(document_id), attempt=attempts):
                    result = await index_document(session, document_id, self.embedder)
        except PERMANENT_ERRORS as e:
            # A poison message: retrying gives the same error. Fail now, don't loop.
            await self.mark_failed(document_id, str(e), attempts)
            await self.streams.ack(self.stream, self.group, message_id)
            return
        except Exception as e:  # noqa: BLE001 - any other error is treated as transient
            # Transient (embedding server down, DB restart...): no XACK. The message stays
            # pending and is reclaimed after WORKER_CLAIM_IDLE_MS, which acts as a backoff.
            log.warning("attempt %d for %s failed: %s", attempts, document_id, e)
            if attempts >= self.settings.worker_max_deliveries:
                await self.dead_letter(message_id, fields, data, repr(e), attempts)
            return

        # ACK only after the transaction committed: a crash before this line means the
        # job runs again, which is safe because indexing is idempotent.
        await self.streams.ack(self.stream, self.group, message_id)
        await publish(
            self.streams,
            self.settings.events_stream,
            DOCUMENT_INDEXED,
            DocumentIndexed(
                document_id=str(document_id),
                chunk_count=result.chunk_count,
                embedded_count=result.embedded_count,
                skipped_unchanged=result.skipped_unchanged,
                duration_ms=result.duration_ms,
            ),
            maxlen=EVENTS_MAXLEN,
        )
        DOCUMENTS_INDEXED.labels(outcome="indexed").inc()
        CHUNKS_EMBEDDED.labels(reused="false").inc(result.embedded_count)
        CHUNKS_EMBEDDED.labels(reused="true").inc(result.skipped_unchanged)
        log.info(
            "indexed %s: %d chunks, %d embedded, %d unchanged, %d ms",
            document_id, result.chunk_count, result.embedded_count, result.skipped_unchanged, result.duration_ms,
        )

    async def mark_failed(self, document_id: UUID, error: str, attempts: int) -> None:
        DOCUMENTS_INDEXED.labels(outcome="failed").inc()
        async with self.sessionmaker() as session:
            document = await session.get(Document, document_id)
            if document is not None:
                document.status = DocumentStatus.FAILED
                document.error = error[:1000]
                await session.commit()
        await publish(
            self.streams,
            self.settings.events_stream,
            DOCUMENT_FAILED,
            DocumentFailed(document_id=str(document_id), error=error[:1000], attempts=attempts),
            maxlen=EVENTS_MAXLEN,
        )
        log.error("document %s failed after %d attempt(s): %s", document_id, attempts, error)

    async def dead_letter(
        self, message_id: str, fields: dict[str, str], data: dict[str, Any], error: str, attempts: int
    ) -> None:
        """Move a message that keeps failing to the DLQ, so it stops blocking and can be inspected."""
        await self.streams.add(
            self.settings.dlq_stream,
            {**fields, "original_id": message_id, "error": error[:1000], "attempts": str(attempts)},
        )
        await self.streams.ack(self.stream, self.group, message_id)
        await self.mark_failed(UUID(data["document_id"]), f"moved to dead-letter queue: {error}", attempts)


async def main() -> None:
    setup_logging()
    settings = get_settings()
    setup_tracing("documind-worker", settings.otel_exporter)
    start_http_server(settings.worker_metrics_port)  # Prometheus scrapes the worker here
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    engine = make_engine(settings.database_url)
    worker = IngestionWorker(
        Streams(redis),
        make_sessionmaker(engine),
        OpenAIEmbedder(settings, max_rps=settings.embedding_max_rps),
        settings,
        name=os.environ.get("WORKER_NAME"),
    )
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        # finish the current message, then exit (graceful shutdown, like Go's ctx cancel)
        loop.add_signal_handler(sig, worker.stop)
    try:
        await worker.run()
    finally:
        await redis.aclose()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())

