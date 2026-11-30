import hashlib
from collections.abc import Iterator

from documind.ingestion.types import Chunk
from documind.tokens import count_tokens, decode_bytes


def build_chunk(index: int, content: str, page: int | None, heading_path: list[str]) -> Chunk:
    return Chunk(
        index=index,
        content=content,
        token_count=count_tokens(content),
        page=page,
        heading_path=list(heading_path),
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
    )


def token_windows(tokens: list[int], size: int, overlap: int) -> Iterator[tuple[int, int, str]]:
    """Yield (start, end, text) windows of at most `size` tokens, overlapping by `overlap`."""
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        start, end, text = _decode_on_char_boundary(tokens, start, end)
        # Re-encoding stripped text can tokenize differently, so check the limit on the result.
        while end - start > 1 and count_tokens(text) > size:
            start, end, text = _decode_on_char_boundary(tokens, start, end - 1)
        if text:
            yield start, end, text
        if end >= len(tokens):
            return
        start = max(end - overlap, start + 1)


def _decode_on_char_boundary(tokens: list[int], start: int, end: int) -> tuple[int, int, str]:
    """One character (an emoji, say) can span two tokens, so a window can cut it in half.

    Move the edges until the bytes decode cleanly. Moving `end` back leaves the character
    for the next window, so it is never lost.
    """
    while end - start > 1:
        try:
            return start, end, decode_bytes(tokens[start:end]).decode().strip()
        except UnicodeDecodeError as e:
            if e.start == 0:
                start += 1
            else:
                end -= 1
    return start, end, decode_bytes(tokens[start:end]).decode(errors="ignore").strip()
