"""Draft golden items with an LLM: "given this chunk, write a question it answers".

The output is a draft. Review every item by hand before adding it to golden.jsonl:
small models write questions that leak the answer, are vague ("What does this say?"),
or copy evidence that isn't really in the chunk.
"""

import json
import logging
import random
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.db.models import Chunk, Document
from documind.evals.dataset_io import GoldenItem
from documind.llm.citations import quote_in_chunk
from documind.llm.client import LLM

log = logging.getLogger("documind.evals")

GENERATE_PROMPT = """You write test questions for a document search system.

Given one PASSAGE, write one question that the passage answers. Rules:
- The question must make sense to someone who has not seen the passage.
- Do not copy long phrases from the passage into the question.
- The answer must be one or two short sentences, taken from the passage.
- evidence must be one sentence copied word for word from the passage that contains the answer.

Reply with JSON: {"question": "...", "answer": "...", "evidence": "..."}"""


class _Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(max_length=300)
    answer: str = Field(max_length=500)
    evidence: str = Field(max_length=400)


async def generate_items(
    sessionmaker: async_sessionmaker[AsyncSession],
    llm: LLM,
    collection_id: UUID,
    count: int,
    seed: int = 7,
    min_tokens: int = 60,
) -> list[GoldenItem]:
    async with sessionmaker() as session:
        rows = list(
            (await session.execute(
                select(Chunk.content, Document.title)
                .join(Document, Document.id == Chunk.document_id)
                .where(Document.collection_id == collection_id, Chunk.token_count >= min_tokens)
                .order_by(Chunk.id)
            )).all()
        )
    random.Random(seed).shuffle(rows)

    items: list[GoldenItem] = []
    for content, title in rows:
        if len(items) >= count:
            break
        completion = await llm.complete(
            [
                {"role": "system", "content": GENERATE_PROMPT},
                {"role": "user", "content": f"PASSAGE:\n{content}"},
            ],
            endpoint="evals.generate",
            json_schema=_Draft.model_json_schema(),
        )
        try:
            draft = _Draft.model_validate_json(completion.text)
        except (ValidationError, json.JSONDecodeError):
            log.warning("skipping a chunk of %s: invalid JSON", title)
            continue
        if not quote_in_chunk(draft.evidence, content):
            log.warning("skipping a chunk of %s: evidence not found in the passage", title)
            continue
        items.append(
            GoldenItem(
                id=f"gen-{len(items) + 1:03d}",
                question=draft.question.strip(),
                expected_answer=draft.answer.strip(),
                document=title,
                evidence=[draft.evidence.strip()],
                source="generated",
            )
        )
    return items
