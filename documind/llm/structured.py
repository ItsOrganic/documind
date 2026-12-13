import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from documind.llm.client import LLM, Completion, Messages

log = logging.getLogger("documind.structured")

Confidence = Literal["high", "medium", "low"]


class Citation(BaseModel):
    chunk_id: str
    quote: str  # short supporting span copied from the chunk


class Answer(BaseModel):
    """The public answer schema from the spec."""

    answer: str
    citations: list[Citation]
    confidence: Confidence
    refused: bool = False


# Limits go into the JSON schema, so servers that turn the schema into a grammar
# (Ollama, llama.cpp) stop a small model from looping on quotes until max_tokens.
MAX_CITATIONS = 8
MAX_QUOTE_CHARS = 300


class _StrictCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(max_length=10)
    quote: str = Field(max_length=MAX_QUOTE_CHARS)


class LLMAnswer(BaseModel):
    """What the model must return. Same shape as Answer, but every field is required and
    extra keys are forbidden: OpenAI's strict JSON-schema mode needs both."""

    model_config = ConfigDict(extra="forbid")
    answer: str
    citations: list[_StrictCitation] = Field(max_length=MAX_CITATIONS)
    confidence: Confidence
    refused: bool

    def to_answer(self) -> Answer:
        return Answer(
            answer=self.answer,
            citations=[Citation(chunk_id=c.chunk_id, quote=c.quote) for c in self.citations],
            confidence=self.confidence,
            refused=self.refused,
        )


ANSWER_SCHEMA: dict[str, Any] = LLMAnswer.model_json_schema()


class StructuredOutputError(Exception):
    """The model returned invalid JSON twice in a row."""


def parse_answer(text: str) -> LLMAnswer:
    # some models wrap JSON in ```json fences even when asked not to
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return LLMAnswer.model_validate_json(cleaned)


async def complete_structured(
    llm: LLM, messages: Messages, endpoint: str
) -> tuple[LLMAnswer, list[Completion]]:
    """Ask for an LLMAnswer; if it doesn't validate, retry once with the error appended.

    Returns the answer and every completion made (for token accounting).
    """
    completions: list[Completion] = []
    for attempt in (1, 2):
        completion = await llm.complete(messages, endpoint=endpoint, json_schema=ANSWER_SCHEMA)
        completions.append(completion)
        try:
            return parse_answer(completion.text), completions
        except (ValidationError, json.JSONDecodeError) as e:
            log.warning("structured output invalid on attempt %d: %s", attempt, _short(e))
            if attempt == 2:
                raise StructuredOutputError(str(_short(e))) from e
            messages = [
                *messages,
                {"role": "assistant", "content": completion.text},
                {
                    "role": "user",
                    "content": (
                        "Your reply was not valid for the required JSON schema:\n"
                        f"{_short(e)}\n"
                        "Reply again with only the corrected JSON object."
                    ),
                },
            ]
    raise AssertionError("unreachable")


def _short(e: Exception) -> str:
    # pydantic errors include the input; keep the message short and free of document text
    if isinstance(e, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'root'}: {err['msg']}" for err in e.errors()
        )
    return str(e)[:300]
