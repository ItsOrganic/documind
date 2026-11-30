"""Print how a file gets chunked, with no server or database:

python -m documind.ingestion.debug some.pdf --strategy structure --size 300 --overlap 50
"""
import argparse
import os
import statistics
import sys
from pathlib import Path

from documind.ingestion.chunkers import get_chunker
from documind.ingestion.detect import SNIFF_BYTES, detect_file_type
from documind.ingestion.errors import ExtractionError, UnsupportedFileType
from documind.ingestion.pipeline import ingest


def main() -> int:
    parser = argparse.ArgumentParser(description="Print the chunks a file produces.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--strategy", choices=["fixed", "structure"], default=os.getenv("CHUNK_STRATEGY", "structure"))
    parser.add_argument("--size", type=int, default=int(os.getenv("CHUNK_SIZE", "300")))
    parser.add_argument("--overlap", type=int, default=int(os.getenv("CHUNK_OVERLAP", "50")))
    parser.add_argument("--summary", action="store_true", help="only print the totals")
    args = parser.parse_args()

    try:
        with args.file.open("rb") as f:
            kind = detect_file_type(args.file.name, f.read(SNIFF_BYTES))
        chunker = get_chunker(args.strategy, args.size, args.overlap)
        chunks = ingest(args.file, kind, chunker)
    except (OSError, ValueError, UnsupportedFileType, ExtractionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if not args.summary:
        for c in chunks:
            page = f"p.{c.page}" if c.page is not None else "-"
            preview = " ".join(c.content.split())[:60]
            print(f"[{c.index:>4}] {page:<6} {c.token_count:>5} tok  {' > '.join(c.heading_path) or '-'}  | {preview}")

    counts = [c.token_count for c in chunks]
    print(
        f"{kind}, {args.strategy}, size={args.size}, overlap={args.overlap}: {len(chunks)} chunks, "
        f"tokens min={min(counts, default=0)} median={int(statistics.median(counts or [0]))} "
        f"max={max(counts, default=0)} total={sum(counts)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
