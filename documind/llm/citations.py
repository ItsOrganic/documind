import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from uuid import UUID

from documind.llm.prompts import ContextChunk
from documind.llm.structured import Citation

LABEL = re.compile(r"\[(C\d+)\]")
_WS = re.compile(r"\s+")


@dataclass
class ValidatedCitation:
    label: str
    chunk_id: UUID
    quote: str
    quote_found: bool  # False: the quote isn't in the chunk, so it may be made up


@dataclass
class CitationCheck:
    citations: list[ValidatedCitation]
    invalid_labels: list[str]  # cited by the model but never given to it


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


# A quote counts as found if one unbroken run of this share of its characters is in the chunk.
# Small models often change a word or the punctuation at the end of a copied span.
QUOTE_MATCH_RATIO = 0.9


def quote_in_chunk(quote: str, chunk: str) -> bool:
    q, c = _normalize(quote), _normalize(chunk)
    if not q:
        return False
    if q in c:
        return True
    match = SequenceMatcher(None, c, q, autojunk=False).find_longest_match(0, len(c), 0, len(q))
    return match.size >= QUOTE_MATCH_RATIO * len(q)


def _label_of(chunk_id: str) -> str:
    """Models write "C2", "[C2]" or "c2"; all mean the same label."""
    return chunk_id.strip().strip("[]").upper()


def validate_citations(citations: list[Citation], context: list[ContextChunk]) -> CitationCheck:
    """Keep citations that point at a chunk we actually sent; drop and report the rest.

    Each kept citation maps its label (C2) to the real chunk UUID, and records whether
    its quote really appears in that chunk.
    """
    by_label = {c.label: c for c in context}
    kept: list[ValidatedCitation] = []
    invalid: list[str] = []
    seen: set[tuple[str, str]] = set()
    for citation in citations:
        label = _label_of(citation.chunk_id)
        chunk = by_label.get(label)
        if chunk is None:
            invalid.append(citation.chunk_id)
            continue
        if (label, citation.quote) in seen:
            continue
        seen.add((label, citation.quote))
        kept.append(
            ValidatedCitation(
                label=label,
                chunk_id=chunk.hit.chunk_id,
                quote=citation.quote,
                quote_found=quote_in_chunk(citation.quote, chunk.hit.content),
            )
        )
    return CitationCheck(citations=kept, invalid_labels=invalid)


def labels_in_text(text: str) -> list[str]:
    """Labels cited inline, in first-seen order: "a [C2]. b [C1][C2]." -> ["C2", "C1"]."""
    return list(dict.fromkeys(LABEL.findall(text)))


def strip_invalid_labels(text: str, context: list[ContextChunk]) -> tuple[str, list[str]]:
    """Remove inline [Cn] markers that don't match a chunk in the context."""
    valid = {c.label for c in context}
    invalid = [label for label in labels_in_text(text) if label not in valid]
    cleaned = LABEL.sub(lambda m: m.group(0) if m.group(1) in valid else "", text)
    return cleaned, invalid


def citations_from_text(text: str, context: list[ContextChunk]) -> list[ValidatedCitation]:
    """For streamed answers, which have no JSON: one citation per valid inline label."""
    by_label = {c.label: c for c in context}
    return [
        ValidatedCitation(label=label, chunk_id=by_label[label].hit.chunk_id, quote="", quote_found=False)
        for label in labels_in_text(text)
        if label in by_label
    ]
