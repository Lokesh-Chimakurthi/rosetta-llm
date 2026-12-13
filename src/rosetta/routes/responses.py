"""POST /v1/responses — OpenAI Responses endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import Response

from rosetta.pipeline import handle
from rosetta.routes.deps import PayloadDep
from rosetta.routes.schemas import error_responses, request_body_doc

router = APIRouter(prefix="/v1", tags=["responses"])


@router.post(
    "/responses",
    response_model=None,
    summary="Create a model response",
    description=(
        "OpenAI Responses request body, forwarded verbatim to `openai_responses` providers "
        "(only `model` is rewritten) and translated for others. With `stream: true` the reply "
        "is Server-Sent Events. Errors use the OpenAI envelope."
    ),
    responses=error_responses("openai_responses", 400, 401, 404, 413, 429, 502, 504),
    openapi_extra=request_body_doc("openai_responses"),
)
async def responses(payload: PayloadDep, request: Request) -> Response:
    return await handle("openai_responses", payload, request)
