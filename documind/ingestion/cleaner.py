import math
import re
from collections import Counter

from documind.ingestion.types import Block

_MIN_PAGES_FOR_REPEATS = 3
_REPEAT_RATIO = 0.5  # 0.5, not higher: books alternate headers on odd and even pages
_EDGE_LINES = 2  # how many lines at the top and bottom of a page can be header/footer

_SPACES = re.compile(r"[ \t\f\v\xa0]+")
_DIGITS = re.compile(r"\d+")
_LINE_END_HYPHEN = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_BLANK_RUN = re.compile(r"\n{3,}")
# table-of-contents leaders: "Introduction . . . . . . 4"
_DOT_LEADER = re.compile(r" ?(?:\. ?){4,}")


def clean(blocks: list[Block]) -> list[Block]:
    repeated = _repeated_edge_lines([b for b in blocks if b.page is not None])
    cleaned: list[Block] = []
    for block in blocks:
        # Only PDF text is rewritten. Markdown and HTML keep their spacing because
        # it can be meaningful (code indentation, tables).
        text = _clean_page(block.text, repeated) if block.page is not None else block.text
        text = "\n".join(line.rstrip() for line in text.split("\n"))
        text = _BLANK_RUN.sub("\n\n", text).strip()
        if text:
            cleaned.append(Block(text=text, page=block.page, heading_path=list(block.heading_path)))
    return cleaned


def _clean_page(text: str, repeated: set[str]) -> str:
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    filled = [i for i, line in enumerate(lines) if line]
    edges = set(filled[:_EDGE_LINES] + filled[-_EDGE_LINES:])
    kept = [line for i, line in enumerate(lines) if i not in edges or _signature(line) not in repeated]
    text = _LINE_END_HYPHEN.sub("", "\n".join(kept))
    return _DOT_LEADER.sub(" ", text)


def _repeated_edge_lines(pages: list[Block]) -> set[str]:
    """Signatures of lines found at the edges of many pages: headers, footers, page numbers."""
    if len(pages) < _MIN_PAGES_FOR_REPEATS:
        return set()

    seen: Counter[str] = Counter()
    for page in pages:
        filled = [line for line in page.text.split("\n") if line.strip()]
        seen.update({_signature(line) for line in filled[:_EDGE_LINES] + filled[-_EDGE_LINES:]})

    threshold = max(_MIN_PAGES_FOR_REPEATS, math.ceil(len(pages) * _REPEAT_RATIO))
    return {signature for signature, count in seen.items() if count >= threshold}


def _signature(line: str) -> str:
    """Digits become "#" so "Page 3" and "Page 4" count as the same line."""
    return _DIGITS.sub("#", _SPACES.sub(" ", line).strip())
