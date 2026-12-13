"""POST /v1/messages — Anthropic Messages endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from rosetta.pipeline import handle
from rosetta.routes.deps import PayloadDep
from rosetta.routes.schemas import CountTokensResponse, error_responses, request_body_doc
from rosetta.tokens import count_tokens_anthropic

router = APIRouter(prefix="/v1", tags=["messages"])


@router.post(
    "/messages",
    response_model=None,
    summary="Create a message",
    description=(
        "Anthropic Messages request body, forwarded verbatim to `anthropic` providers "
        "(only `model` is rewritten) and translated for others. With `stream: true` the reply "
        "is Server-Sent Events. Errors use the Anthropic envelope."
    ),
    responses=error_responses("anthropic", 400, 401, 404, 413, 429, 502, 504),
    openapi_extra=request_body_doc("anthropic"),
)
async def create_message(payload: PayloadDep, request: Request) -> Response:
    return await handle("anthropic", payload, request)


@router.post(
    "/messages/count_tokens",
    response_model=CountTokensResponse,
    summary="Count input tokens",
    description=(
        "Approximate input token count for an Anthropic Messages body, computed locally with "
        "tiktoken `o200k_base`; real counts can differ by roughly 5-15%. No upstream call."
    ),
    responses=error_responses("anthropic", 400, 401, 413),
    openapi_extra=request_body_doc("anthropic"),
)
async def count_tokens(payload: PayloadDep) -> CountTokensResponse:
    # tiktoken is CPU-bound; keep it off the event loop.
    tokens = await run_in_threadpool(count_tokens_anthropic, payload)
    return CountTokensResponse(input_tokens=tokens)
