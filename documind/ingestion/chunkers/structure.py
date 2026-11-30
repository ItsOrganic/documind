import re
from collections.abc import Iterable
from itertools import groupby

from documind.ingestion.chunkers.build import build_chunk, token_windows
from documind.ingestion.types import Block, Chunk
from documind.tokens import count_tokens, encode

_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_JOINER = "\n\n"


class StructureChunker:
    """Packs whole paragraphs into chunks and never crosses a heading or page boundary.

    A paragraph longer than `size` falls back to token windows, the only place `overlap`
    is used: chunks made of whole paragraphs already start and end at natural boundaries.
    """

    def __init__(self, size: int, overlap: int) -> None:
        self.size = size
        self.overlap = overlap

    def chunk(self, blocks: list[Block]) -> list[Chunk]:
        chunks: list[Chunk] = []

        def add(content: str, page: int | None, heading_path: list[str]) -> None:
            chunks.append(build_chunk(len(chunks), content, page, heading_path))

        for (heading_key, page), section in groupby(blocks, key=lambda b: (tuple(b.heading_path), b.page)):
            heading_path = list(heading_key)
            pending: list[str] = []

            for paragraph in _paragraphs(section):
                if count_tokens(_JOINER.join([*pending, paragraph])) <= self.size:
                    pending.append(paragraph)
                    continue
                if pending:
                    add(_JOINER.join(pending), page, heading_path)
                    pending = []
                if count_tokens(paragraph) <= self.size:
                    pending.append(paragraph)
                else:
                    for _, _, text in token_windows(encode(paragraph), self.size, self.overlap):
                        add(text, page, heading_path)

            if pending:
                add(_JOINER.join(pending), page, heading_path)
        return chunks


def _paragraphs(section: Iterable[Block]) -> list[str]:
    return [p.strip() for block in section for p in _PARAGRAPH_BREAK.split(block.text) if p.strip()]
