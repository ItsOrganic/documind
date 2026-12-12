from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from documind.config import Settings
from documind.observability.log import LLMCallLogger

Messages = list[ChatCompletionMessageParam]


@dataclass
class Completion:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None


@dataclass
class StreamEvent:
    """One piece of a streamed answer: a text delta, or the final usage numbers."""

    delta: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLM(Protocol):
    model: str

    async def complete(
        self, messages: Messages, *, endpoint: str, json_schema: dict[str, Any] | None = None
    ) -> Completion: ...

    def stream(self, messages: Messages, *, endpoint: str) -> AsyncIterator[StreamEvent]: ...


class OpenAICompatibleLLM:
    """Chat completions against any OpenAI-compatible server (OpenAI, Ollama, a gateway)."""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self.client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
        )
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    async def complete(
        self, messages: Messages, *, endpoint: str, json_schema: dict[str, Any] | None = None
    ) -> Completion:
        extra: dict[str, Any] = {}
        if json_schema is not None:
            # Structured output: the server constrains generation to this schema.
            # Ollama and OpenAI both accept it; we still validate the result ourselves.
            extra["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": json_schema, "strict": True},
            }
        with LLMCallLogger(endpoint, self.model) as log:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **extra,
            )
            log.record_usage(response.usage)
        return Completion(
            text=response.choices[0].message.content or "",
            model=response.model,
            prompt_tokens=log.prompt_tokens,
            completion_tokens=log.completion_tokens,
        )

    async def stream(self, messages: Messages, *, endpoint: str) -> AsyncIterator[StreamEvent]:
        with LLMCallLogger(endpoint, self.model) as log:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            async for chunk in stream:
                log.record_usage(chunk.usage)
                if chunk.choices and chunk.choices[0].delta.content:
                    yield StreamEvent(delta=chunk.choices[0].delta.content)
            yield StreamEvent(prompt_tokens=log.prompt_tokens, completion_tokens=log.completion_tokens)


class FakeLLM:
    """Returns canned text and records every prompt. For fast, free tests."""

    def __init__(self, replies: list[str] | None = None, model: str = "fake-llm") -> None:
        self.replies = list(replies or ["fake answer [C1]"])
        self.model = model
        self.calls: list[Messages] = []

    def _next(self) -> str:
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    async def complete(
        self, messages: Messages, *, endpoint: str, json_schema: dict[str, Any] | None = None
    ) -> Completion:
        self.calls.append(messages)
        return Completion(text=self._next(), model=self.model, prompt_tokens=100, completion_tokens=20)

    async def stream(self, messages: Messages, *, endpoint: str) -> AsyncIterator[StreamEvent]:
        self.calls.append(messages)
        for word in self._next().split(" "):
            yield StreamEvent(delta=word + " ")
        yield StreamEvent(prompt_tokens=100, completion_tokens=20)
