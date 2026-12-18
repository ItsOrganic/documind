"""Inspect and re-drive the dead-letter stream.

    python -m documind.ingestion.dlq list
    python -m documind.ingestion.dlq redrive <entry-id> [<entry-id> ...]
    python -m documind.ingestion.dlq redrive --all
    python -m documind.ingestion.dlq drop <entry-id>
"""

import argparse
import asyncio
import json
from uuid import UUID

from redis.asyncio import Redis

from documind.config import get_settings
from documind.db.models import Document, DocumentStatus
from documind.db.session import make_engine, make_sessionmaker
from documind.ingestion.events import decode
from documind.ingestion.streams import Streams


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    streams = Streams(redis)
    try:
        entries = await streams.range(settings.dlq_stream)
        if args.command == "list":
            if not entries:
                print("dead-letter queue is empty")
            for entry_id, fields in entries:
                _, data = decode(fields)
                print(json.dumps({
                    "id": entry_id,
                    "document_id": data.get("document_id"),
                    "attempts": fields.get("attempts"),
                    "error": fields.get("error"),
                }))
            return 0

        selected = entries if args.all else [e for e in entries if e[0] in set(args.ids)]
        if not selected:
            print("no matching entries")
            return 1

        if args.command == "drop":
            await streams.delete(settings.dlq_stream, *[e[0] for e in selected])
            print(f"dropped {len(selected)}")
            return 0

        # redrive: reset the document and publish the original event again with a fresh
        # delivery count; remove it from the DLQ only after it is back on the stream
        engine = make_engine(settings.database_url)
        sessionmaker = make_sessionmaker(engine)
        try:
            for entry_id, fields in selected:
                _, data = decode(fields)
                async with sessionmaker() as session:
                    document = await session.get(Document, UUID(data["document_id"]))
                    if document is None:
                        print(f"{entry_id}: document is gone, dropping")
                        await streams.delete(settings.dlq_stream, entry_id)
                        continue
                    document.status = DocumentStatus.UPLOADED
                    document.error = None
                    await session.commit()
                new_id = await streams.add(settings.ingest_stream, {"type": fields["type"], "data": fields["data"]})
                await streams.delete(settings.dlq_stream, entry_id)
                print(f"{entry_id} -> {new_id}")
        finally:
            await engine.dispose()
        return 0
    finally:
        await redis.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m documind.ingestion.dlq")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for name in ("redrive", "drop"):
        cmd = sub.add_parser(name)
        cmd.add_argument("ids", nargs="*")
        cmd.add_argument("--all", action="store_true")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
