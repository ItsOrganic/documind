"""Prompts are versioned: eval runs record PROMPT_VERSION, so a score change can be traced
to the prompt that caused it. Edit a prompt -> bump the version."""

from dataclasses import dataclass

from documind.llm.client import Messages
from documind.llm.prompts.v2 import JSON_INSTRUCTIONS, SYSTEM_PROMPT
from documind.retrieval.types import SearchHit
from documind.tokens import count_tokens

PROMPT_VERSION = "v2"


@dataclass
class ContextChunk:
    label: str  # "C1"
    hit: SearchHit


def select_within_budget(hits: list[SearchHit], budget_tokens: int) -> list[SearchHit]:
    """Keep the best hits whose text fits in the token budget, in rank order.

    A chunk that doesn't fit is skipped, not cut: half a chunk can drop the sentence
    that answers the question, and a cut quote can't be checked against the source.
    """
    kept: list[SearchHit] = []
    used = 0
    for hit in hits:
        cost = count_tokens(hit.content) + 20  # label, title and page line
        if used + cost > budget_tokens:
            continue
        kept.append(hit)
        used += cost
    return kept


def order_for_context(hits: list[SearchHit]) -> list[SearchHit]:
    """Put the strongest hits at the start and end of the context, the weakest in the middle.

    Models use information at the edges of a long prompt more reliably than the middle
    ("lost in the middle", Liu et al. 2023). Ranks 1..5 become 1, 3, 5, 4, 2.
    """
    front = hits[0::2]
    back = hits[1::2]
    return front + back[::-1]


def label_chunks(hits: list[SearchHit]) -> list[ContextChunk]:
    return [ContextChunk(label=f"C{i}", hit=h) for i, h in enumerate(hits, start=1)]


def _source_line(hit: SearchHit) -> str:
    parts = [hit.document_title]
    if hit.heading_path:
        parts.append(" > ".join(hit.heading_path))
    if hit.page is not None:
        parts.append(f"page {hit.page}")
    return ", ".join(parts)


def format_context(chunks: list[ContextChunk]) -> str:
    return "\n\n".join(
        f"[{c.label}] ({_source_line(c.hit)})\n{c.hit.content}" for c in chunks
    )


def build_messages(
    question: str, chunks: list[ContextChunk], structured: bool = False
) -> Messages:
    # Rules go in the system message; the question goes last, after the context, where the
    # model attends to it most. A one-line reminder of the main rule sits next to the question.
    user = (
        f"Context:\n\n{format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer from the context only, citing chunk labels like [C1]."
    )
    system = SYSTEM_PROMPT + ("\n\n" + JSON_INSTRUCTIONS if structured else "")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


REFUSAL_MESSAGE = "I could not find this in your documents."
