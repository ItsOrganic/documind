import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from documind.api.deps import LLMDep
from documind.llm.client import Messages

router = APIRouter(tags=["chat"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    model: str


def _messages(message: str) -> Messages:
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": message},
    ]


def sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, llm: LLMDep) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        async for event in llm.stream(_messages(req.message), endpoint="/chat/stream"):
            if event.delta:
                yield sse("token", event.delta)
        yield sse("done", {})

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/chat")
async def chat(req: ChatRequest, llm: LLMDep) -> ChatResponse:
    completion = await llm.complete(_messages(req.message), endpoint="/chat")
    return ChatResponse(response=completion.text, model=completion.model)
