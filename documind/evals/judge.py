"""LLM-as-judge for answer quality.

Design choices, each against a known judge bias or source of noise:
- temperature 0 and fixed, versioned prompts: the same answer gets the same score.
- one question per call (faithfulness, relevance, citation support): a judge asked
  for several scores at once lets one score colour the others.
- the judge never sees which config produced the answer.
- the rubric says length is not quality (verbosity bias).
- answers are scored alone, never compared side by side (no position bias to fight).
Remaining weakness: by default the judge is the same small model that wrote the
answers, which tends to approve its own style (self-preference). Set JUDGE_MODEL to a
stronger model when one is available.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

log = logging.getLogger("documind.judge")

JUDGE_PROMPT_VERSION = "j1"

FAITHFULNESS_PROMPT = """You check whether an answer is supported by source text.

Split the ANSWER into short factual claims. Ignore citation labels like [C1].
For each claim decide if the SOURCES state it, directly or by plain paraphrase.
A claim that is true in general but not stated in the SOURCES is NOT supported.

Reply with JSON: {"claims": [{"claim": "...", "supported": true}]}"""

RELEVANCE_PROMPT = """You rate how well an answer addresses a question.

Score from 1 to 5:
5 = answers exactly what was asked
4 = answers it, with minor gaps or extra material
3 = partly answers it
2 = mentions the topic but does not answer it
1 = does not address the question
Do not judge whether the facts are true. A longer answer is not a better answer.

Reply with JSON: {"score": 3}"""

CITATION_PROMPT = """You check whether each cited source supports the sentence that cites it.

For every PAIR, answer true only if the SOURCE states what the SENTENCE says.

Reply with JSON: {"results": [{"pair": 1, "supported": true}]}"""


class _Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    supported: bool


class _Faithfulness(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[_Claim] = Field(max_length=20)


class _Relevance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: int = Field(ge=1, le=5)


class _PairResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pair: int
    supported: bool


class _Citations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[_PairResult] = Field(max_length=30)


@dataclass
class JudgeScores:
    faithfulness: float | None = None
    relevance: int | None = None
    citation_precision: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_LABEL = re.compile(r"\[(C\d+)\]")


def cited_sentences(answer: str) -> list[tuple[str, str]]:
    """(sentence, label) for every label cited in a sentence. "A [C1]. B [C2][C3]." gives
    three pairs. A label at the start of the next sentence belongs to the one before it."""
    pairs: list[tuple[str, str]] = []
    previous = ""
    for sentence in _SENTENCE.split(answer.strip()):
        labels = _LABEL.findall(sentence)
        text = _LABEL.sub("", sentence).strip()
        if labels and not text and previous:
            text = previous
        for label in dict.fromkeys(labels):
            if text:
                pairs.append((text, label))
        previous = text or previous
    return pairs


class Judge:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    async def _ask[M: BaseModel](self, system: str, user: str, schema: type[M]) -> M | None:
        for _ in range(2):
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=700,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "grade", "schema": schema.model_json_schema(), "strict": True},
                },
            )
            text = response.choices[0].message.content or ""
            try:
                return schema.model_validate_json(text)
            except (ValidationError, json.JSONDecodeError):
                log.warning("judge returned invalid JSON for %s", schema.__name__)
        return None

    async def faithfulness(self, answer: str, sources: list[str]) -> tuple[float | None, list[dict[str, Any]]]:
        user = "SOURCES:\n" + "\n\n".join(sources) + f"\n\nANSWER:\n{answer}"
        result = await self._ask(FAITHFULNESS_PROMPT, user, _Faithfulness)
        if result is None or not result.claims:
            return None, []
        claims = [c.model_dump() for c in result.claims]
        return sum(c.supported for c in result.claims) / len(result.claims), claims

    async def relevance(self, question: str, answer: str) -> int | None:
        result = await self._ask(RELEVANCE_PROMPT, f"QUESTION:\n{question}\n\nANSWER:\n{answer}", _Relevance)
        return result.score if result else None

    async def citation_precision(
        self, answer: str, chunks_by_label: dict[str, str]
    ) -> tuple[float | None, list[dict[str, Any]]]:
        pairs = [(s, label) for s, label in cited_sentences(answer) if label in chunks_by_label]
        if not pairs:
            return None, []
        user = "\n\n".join(
            f"PAIR {n}\nSENTENCE: {sentence}\nSOURCE: {chunks_by_label[label]}"
            for n, (sentence, label) in enumerate(pairs, start=1)
        )
        result = await self._ask(CITATION_PROMPT, user, _Citations)
        if result is None:
            return None, []
        verdicts = {r.pair: r.supported for r in result.results}
        # a pair the judge skipped counts as unsupported: no evidence it is supported
        supported = [verdicts.get(n, False) for n in range(1, len(pairs) + 1)]
        details = [
            {"sentence": s, "label": label, "supported": ok}
            for (s, label), ok in zip(pairs, supported, strict=True)
        ]
        return sum(supported) / len(supported), details
