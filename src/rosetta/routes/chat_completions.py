"""POST /v1/chat/completions — OpenAI Chat Completions endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import Response

from rosetta.pipeline import handle
from rosetta.routes.deps import PayloadDep
from rosetta.routes.schemas import error_responses, request_body_doc

router = APIRouter(prefix="/v1", tags=["chat"])


@router.post(
    "/chat/completions",
    response_model=None,
    summary="Create a chat completion",
    description=(
        "OpenAI Chat Completions request body, forwarded verbatim to `openai_chat` providers "
        "(only `model` is rewritten) and translated for others. With `stream: true` the reply "
        "is Server-Sent Events ending in `data: [DONE]`. Errors use the OpenAI envelope."
    ),
    responses=error_responses("openai_chat", 400, 401, 404, 413, 429, 502, 504),
    openapi_extra=request_body_doc("openai_chat"),
)
async def chat_completions(payload: PayloadDep, request: Request) -> Response:
    return await handle("openai_chat", payload, request)
