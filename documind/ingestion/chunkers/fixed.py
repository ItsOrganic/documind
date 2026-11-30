from documind.ingestion.chunkers.build import build_chunk, token_windows
from documind.ingestion.types import Block, Chunk
from documind.tokens import encode


class FixedChunker:
    """Slides a token window over the whole document, ignoring its structure."""

    def __init__(self, size: int, overlap: int) -> None:
        self.size = size
        self.overlap = overlap

    def chunk(self, blocks: list[Block]) -> list[Chunk]:
        tokens: list[int] = []
        spans: list[tuple[int, int, Block]] = []
        for block in blocks:
            block_tokens = encode(f"{block.text}\n\n")
            spans.append((len(tokens), len(tokens) + len(block_tokens), block))
            tokens.extend(block_tokens)

        chunks: list[Chunk] = []
        for start, end, text in token_windows(tokens, self.size, self.overlap):
            source = _dominant_block(spans, start, end)
            chunks.append(build_chunk(len(chunks), text, source.page, source.heading_path))
        return chunks


def _dominant_block(spans: list[tuple[int, int, Block]], start: int, end: int) -> Block:
    """The block holding most of this window, so a citation points to where most of the text is.

    Using the block at `start` would cite the wrong page: a window often starts with a few
    overlap tokens from the end of the previous page.
    """
    return max(spans, key=lambda span: min(end, span[1]) - max(start, span[0]))[2]
