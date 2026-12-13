"""Request and response Pydantic models for route endpoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from rosetta.config import Format


class ProxyRequest(BaseModel):
    """OpenAPI documentation of the inference bodies; never used to parse them.

    Rosetta reads only `model` and `stream`; every other field is forwarded
    or translated.
    """

    model: str = Field(min_length=1, description="`<provider>/<model>`, an alias, or a bare id")
    stream: bool = Field(default=False, description="Reply with Server-Sent Events")
    model_config = ConfigDict(extra="allow")


_REFERENCES: dict[Format, tuple[str, str]] = {
    "anthropic": ("Anthropic Messages", "https://platform.claude.com/docs/en/api/messages"),
    "openai_chat": (
        "OpenAI Chat Completions",
        "https://platform.openai.com/docs/api-reference/chat",
    ),
    "openai_responses": (
        "OpenAI Responses",
        "https://platform.openai.com/docs/api-reference/responses",
    ),
}


def request_body_doc(fmt: Format) -> dict[str, Any]:
    """`openapi_extra` documenting `fmt`'s request body without FastAPI parsing it."""
    name, url = _REFERENCES[fmt]
    return {
        "requestBody": {
            "required": True,
            "description": (
                f"A {name} request body ([reference]({url})). Rosetta reads `model` and "
                "`stream`; every other field is forwarded or translated."
            ),
            "content": {"application/json": {"schema": ProxyRequest.model_json_schema()}},
        }
    }


class HealthResponse(BaseModel):
    status: str
    message: str | None = None


class ProviderStatusItem(BaseModel):
    key: str
    format: str
    last_status: str
    last_check_ts: float | None


class ProvidersResponse(BaseModel):
    providers: list[ProviderStatusItem]


class RefreshResponse(BaseModel):
    refreshed: bool
    models: int


class CountTokensResponse(BaseModel):
    input_tokens: int


class OpenAIModelListResponse(BaseModel):
    object: str = "list"
    data: list[dict[str, Any]]


class AnthropicModelPageResponse(BaseModel):
    data: list[dict[str, Any]]
    has_more: bool
    first_id: str
    last_id: str


class AnthropicErrorDetail(BaseModel):
    type: str
    message: str


class AnthropicErrorResponse(BaseModel):
    """Error envelope for Anthropic Messages endpoints."""

    type: Literal["error"] = "error"
    error: AnthropicErrorDetail
    request_id: str | None = None


class OpenAIErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None
    param: str | None = None


class OpenAIErrorResponse(BaseModel):
    """Error envelope for OpenAI Chat Completions and Responses endpoints."""

    error: OpenAIErrorDetail


_STATUS_DESCRIPTIONS: dict[int, str] = {
    400: "The body is not a JSON object, `model` is missing or empty, the model id has an empty model name, or the request could not be translated. A translated upstream context-length rejection is a 400 whose message starts `prompt is too long` (Anthropic) or whose `code` is `context_length_exceeded` (OpenAI).",
    413: "The body is larger than `proxy.max_request_bytes` (default 32 MiB).",
    404: "Model id resolves to no provider: send `<provider>/<model>`, add an `[aliases]` entry, or set `default_provider`.",
    401: "Proxy API keys are configured and neither `Authorization: Bearer` nor `x-api-key` matched.",
    429: "Relayed from the upstream provider with its status and message; any upstream error status is relayed the same way.",
    502: "The upstream provider could not be reached or broke the connection, or its response could not be translated.",
    504: "The upstream provider timed out.",
}


def error_responses(
    fmt: Format, *statuses: int, descriptions: Mapping[int, str] | None = None
) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses` entries documenting `statuses` with `fmt`'s envelope.

    `descriptions` replaces the shared wording for a route whose cause differs.
    """
    model = AnthropicErrorResponse if fmt == "anthropic" else OpenAIErrorResponse
    text = {**_STATUS_DESCRIPTIONS, **(descriptions or {})}
    return {s: {"model": model, "description": text[s]} for s in statuses}
