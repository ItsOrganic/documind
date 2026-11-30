from typing import Protocol

from documind.ingestion.chunkers.fixed import FixedChunker
from documind.ingestion.chunkers.structure import StructureChunker
from documind.ingestion.types import Block, Chunk


class Chunker(Protocol):
    def chunk(self, blocks: list[Block]) -> list[Chunk]: ...


CHUNKERS: dict[str, type[FixedChunker | StructureChunker]] = {
    "fixed": FixedChunker,
    "structure": StructureChunker,
}


def get_chunker(strategy: str, size: int, overlap: int) -> Chunker:
    if strategy not in CHUNKERS:
        raise ValueError(f"unknown chunking strategy {strategy!r}, expected one of {sorted(CHUNKERS)}")
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"need size > 0 and 0 <= overlap < size, got size={size} overlap={overlap}")
    return CHUNKERS[strategy](size, overlap)
