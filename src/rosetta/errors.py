"""Error envelopes, status-to-type tables and upstream error translation.

The one home for what an error looks like to a client: every JSON response
and every error body in `src/` is built here.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import orjson
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from rosetta.config import Format
from rosetta.observability import request_log
from rosetta.upstream import UpstreamError, UpstreamResponse

# https://platform.claude.com/docs/en/api/errors#http-errors
_ANTHROPIC_TYPES: Mapping[int, str] = {
    400: "invalid_request_error",
    401: "authentication_error",
    402: "billing_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "request_too_large",
    429: "rate_limit_error",
    504: "timeout_error",
    529: "overloaded_error",
}
_CHAT_TYPES: Mapping[int, str] = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "invalid_request_error",
    429: "rate_limit_error",
}
# https://www.openresponses.org/specification#error-types; `model_error` is
# reserved for model-side stream failures.
_RESPONSES_TYPES: Mapping[int, str] = {
    400: "invalid_request",
    401: "invalid_request",
    403: "invalid_request",
    404: "not_found",
    409: "invalid_request",
    413: "invalid_request",
    429: "too_many_requests",
}
# (other 4xx, 5xx) per format.
_FALLBACK_TYPES: Mapping[Format, tuple[str, str]] = {
    "anthropic": ("invalid_request_error", "api_error"),
    "openai_chat": ("invalid_request_error", "server_error"),
    "openai_responses": ("invalid_request", "server_error"),
}
_TYPES: Mapping[Format, Mapping[int, str]] = {
    "anthropic": _ANTHROPIC_TYPES,
    "openai_chat": _CHAT_TYPES,
    "openai_responses": _RESPONSES_TYPES,
}

# The status an upstream's error `type` or `code` stands for, whatever its format,
# so a client gets its own format's type for it (`error_type_for`). Anthropic:
# https://platform.claude.com/docs/en/api/errors; Chat types and codes:
# https://platform.openai.com/docs/guides/error-codes; Responses `error.code`:
# the openai SDK's `ResponseError`, and Open Responses' error types.
_UPSTREAM_ERROR_STATUS: Mapping[str, int] = {
    "invalid_request_error": 400,
    "invalid_request": 400,
    "context_length_exceeded": 400,
    "invalid_prompt": 400,
    "data_residency_mismatch": 400,
    "bio_policy": 400,
    "misalignment_policy_violation": 400,
    "invalid_image": 400,
    "invalid_image_format": 400,
    "invalid_base64_image": 400,
    "invalid_image_url": 400,
    "image_too_large": 400,
    "image_too_small": 400,
    "image_parse_error": 400,
    "image_content_policy_violation": 400,
    "invalid_image_mode": 400,
    "image_file_too_large": 400,
    "unsupported_image_media_type": 400,
    "empty_image_file": 400,
    "failed_to_download_image": 400,
    "image_file_not_found": 400,
    "authentication_error": 401,
    "invalid_api_key": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "not_found": 404,
    "model_not_found": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "too_many_requests": 429,
    "insufficient_quota": 429,
    "api_error": 500,
    "server_error": 500,
    "model_error": 500,
    "timeout_error": 504,
    "vector_store_timeout": 504,
    "overloaded_error": 529,
}

_UPSTREAM_TEXT_LIMIT = 512
# Claude Code compacts on this wording (or `capability_rejected: prompt_too_long`):
# https://code.claude.com/docs/en/claude-apps-gateway-config#upstream-error-messages
_PROMPT_TOO_LONG = "prompt is too long: "
_CONTEXT_LENGTH_CODE = "context_length_exceeded"
_CONTEXT_LENGTH_WORDING = re.compile(
    r"maximum context length|context length exceeded|context window|prompt is too long"
    r"|too many tokens"
    # Amazon Bedrock; Gemini.
    r"|input is too long|exceeds the maximum number of tokens",
    re.IGNORECASE,
)
_CONTEXT_LENGTH_PARAM: Mapping[Format, str] = {
    "openai_chat": "messages",
    "openai_responses": "input",
}

REQUEST_UNTRANSLATABLE = (
    "the request could not be translated to the provider's API format; check the body "
    "against this endpoint's API reference"
)
RESPONSE_UNTRANSLATABLE = "the provider's response could not be translated to this API's format"


def inbound_format_for(path: str, headers: Mapping[str, str]) -> Format:
    """The API format whose error envelope a request gets.

    Args:
        headers: Request headers with lower-case names.
    """
    if path.startswith("/v1/messages"):
        return "anthropic"
    if path == "/v1/chat/completions":
        return "openai_chat"
    if path.startswith("/v1/responses"):
        return "openai_responses"
    if path.startswith("/v1/models") and "anthropic-version" in headers:
        return "anthropic"
    return "openai_chat"


def error_type_for(fmt: Format, status: int) -> str:
    """The error `type` `fmt`'s API uses for `status`."""
    known = _TYPES[fmt].get(status)
    if known is not None:
        return known
    client, server = _FALLBACK_TYPES[fmt]
    return server if status >= 500 else client


def upstream_error_status(*codes: object, default: int = 502) -> int:
    """The status the first recognized upstream error `type` or `code` in `codes` stands for.

    `default` (502: the upstream failed, why unknown) when none is recognized.
    """
    for code in codes:
        if isinstance(code, str) and (status := _UPSTREAM_ERROR_STATUS.get(code)) is not None:
            return status
    return default


def error_body(
    fmt: Format,
    status: int,
    message: str,
    *,
    error_type: str | None = None,
    code: str | None = None,
    param: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """The error envelope of `fmt`'s API.

    `code` and `param` exist only in the OpenAI envelope. The Anthropic one
    carries `request_id`: `request_id` when given, else Rosetta's own.
    """
    kind = error_type or error_type_for(fmt, status)
    if fmt == "anthropic":
        body: dict[str, Any] = {"type": "error", "error": {"type": kind, "message": message}}
        rid = request_id or request_log().request_id
        if rid:
            body["request_id"] = rid
        return body
    return {"error": {"message": message, "type": kind, "code": code, "param": param}}


def json_response(
    content: Any, status: int = 200, headers: Mapping[str, str] | None = None
) -> Response:
    """An `application/json` response serialized with orjson."""
    return Response(
        content=orjson.dumps(content),
        status_code=status,
        headers=dict(headers) if headers else None,
        media_type="application/json",
    )


def error_response(
    fmt: Format,
    status: int,
    message: str,
    *,
    error_type: str | None = None,
    code: str | None = None,
    param: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """A JSON error response in `fmt`'s envelope; `error_type` defaults per `error_type_for`."""
    return json_response(
        error_body(fmt, status, message, error_type=error_type, code=code, param=param),
        status,
        headers,
    )


def transport_status(err: UpstreamError) -> int:
    """504 for a timeout, 502 for a connect or protocol failure."""
    return 504 if err.kind == "timeout" else 502


def transport_error_response(fmt: Format, err: UpstreamError) -> Response:
    return error_response(fmt, transport_status(err), str(err))


def format_stream_error(fmt: Format, error_type: str, message: str) -> bytes:
    """An inline stream error event in `fmt`'s format."""
    body = orjson.dumps(error_body(fmt, 0, message, error_type=error_type))
    if fmt == "anthropic":
        return b"event: error\ndata: " + body + b"\n\n"
    return b"data: " + body + b"\n\n"


def translate_upstream_error(
    resp: UpstreamResponse,
    provider_format: Format,
    inbound_format: Format,
    *,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """Re-envelope an upstream error status for a client speaking another format.

    Keeps the upstream status and wording. A context-length rejection is
    reworded so each client recognizes it: Anthropic's `prompt is too long`
    (status 400), OpenAI's `context_length_exceeded` code.
    """
    message, code, param = _error_fields(resp.body, provider_format)
    status = resp.status
    if _is_context_length(status, message, code):
        if inbound_format == "anthropic":
            if not message.lower().startswith(_PROMPT_TOO_LONG.rstrip(": ")):
                message = _PROMPT_TOO_LONG + message
            status = 400
        else:
            code, param = _CONTEXT_LENGTH_CODE, _CONTEXT_LENGTH_PARAM[inbound_format]
    body = error_body(
        inbound_format,
        status,
        message,
        code=code,
        param=param,
        request_id=resp.headers.get("request-id"),
    )
    return json_response(body, status, headers)


def _error_fields(body: bytes, provider_format: Format) -> tuple[str, str | None, str | None]:
    """`(message, code, param)` from any of the three envelopes, else the body text."""
    try:
        payload = orjson.loads(body)
    except orjson.JSONDecodeError:
        payload = None
    err = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(err, dict) and isinstance(message := err.get("message"), str):
        if provider_format == "anthropic":
            return message, None, None
        code, param = err.get("code"), err.get("param")
        return (
            message,
            code if isinstance(code, str) else None,
            param if isinstance(param, str) else None,
        )
    return body.decode(errors="replace")[:_UPSTREAM_TEXT_LIMIT], None, None


def _is_context_length(status: int, message: str, code: str | None) -> bool:
    if status not in (400, 413):
        return False
    return code == _CONTEXT_LENGTH_CODE or _CONTEXT_LENGTH_WORDING.search(message) is not None


class RequestRejected(Exception):
    """A request refused before routing; the app renders it in the path's envelope."""

    def __init__(
        self, status: int, message: str, *, param: str | None = None, log_error: str
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.param = param
        self.log_error = log_error


def _request_format(request: Request) -> Format:
    return inbound_format_for(request.url.path, request.headers)


async def rejected_handler(request: Request, exc: RequestRejected) -> Response:
    request_log().error = exc.log_error
    return error_response(_request_format(request), exc.status, exc.message, param=exc.param)


async def http_error_handler(request: Request, exc: StarletteHTTPException) -> Response:
    """Starlette's routing errors (unknown path, wrong method) in the path's envelope."""
    if exc.status_code == 404:
        message = f"no endpoint at {request.url.path}; /docs lists the API"
    elif exc.status_code == 405:
        message = f"{request.method} is not allowed on {request.url.path}"
    else:
        message = exc.detail
    return error_response(_request_format(request), exc.status_code, message, headers=exc.headers)


async def validation_error_handler(request: Request, exc: RequestValidationError) -> Response:
    """A query or header parameter out of range is a 400, never FastAPI's 422."""
    request_log().error = "invalid_request"
    first = exc.errors()[0]
    loc = [str(part) for part in first.get("loc", ())]
    # `loc` is (source, name, ...); pydantic's `msg` never contains the input value.
    name = ".".join(loc[1:]) or "request"
    source = loc[0] if loc else "request"
    return error_response(
        _request_format(request),
        400,
        f"{source} parameter '{name}': {first.get('msg', 'is invalid')}",
        param=name,
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> Response:
    """500 without exception text; the traceback goes to the server log."""
    return error_response(
        _request_format(request), 500, "internal error in Rosetta; the server log has the details"
    )


# https://code.claude.com/docs/en/llm-gateway-protocol#response-headers
_COPIED_HEADERS = frozenset({"request-id", "x-should-retry"})
_COPIED_PREFIXES = ("anthropic-ratelimit-", "anthropic-priority-", "x-ratelimit-")


def upstream_headers(headers: Mapping[str, str], *, now: datetime) -> dict[str, str]:
    """The upstream response headers a client receives.

    Rate-limit and retry headers are copied; the upstream `x-request-id` is
    renamed `x-upstream-request-id` because Rosetta sends its own.
    `retry-after` becomes integer seconds (Claude Code reads only that form):
    an HTTP-date counts from `now`, and `retry-after-ms` stands in when
    `retry-after` is absent.

    Args:
        headers: Upstream headers with lower-case names.
    """
    out = {
        name: value
        for name, value in headers.items()
        if name in _COPIED_HEADERS or name.startswith(_COPIED_PREFIXES)
    }
    if upstream_id := headers.get("x-request-id"):
        out["x-upstream-request-id"] = upstream_id
    retry_after = _retry_after_seconds(headers, now)
    if retry_after is not None:
        out["retry-after"] = str(retry_after)
    return out


def _retry_after_seconds(headers: Mapping[str, str], now: datetime) -> int | None:
    """RFC 9110 §10.2.3: delay-seconds or an HTTP-date; None when unreadable."""
    value = headers.get("retry-after", "").strip()
    if is_ascii_digits(value):
        return int(value)
    if value:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            # The asctime form carries no zone; every HTTP-date is GMT (RFC 9110 §5.6.7).
            when = when.replace(tzinfo=UTC)
        return max(0, math.ceil((when - now).total_seconds()))
    millis = headers.get("retry-after-ms", "").strip()
    try:
        ms = float(millis)
    except ValueError:
        return None
    if not math.isfinite(ms) or ms < 0:
        return None
    return math.ceil(ms / 1000)


def is_ascii_digits(value: str) -> bool:
    """RFC 9110 `1*DIGIT`; `str.isdigit()` alone also accepts superscript and non-Latin digits."""
    return value.isascii() and value.isdigit()
