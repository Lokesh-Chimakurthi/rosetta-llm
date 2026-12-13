"""FastAPI dependencies for shared application state and request intake."""

from __future__ import annotations

from typing import Annotated, Any, cast

import orjson
from fastapi import Depends, Request

from rosetta.config import Config
from rosetta.errors import RequestRejected, is_ascii_digits
from rosetta.upstream import UpstreamClient


def get_config(request: Request) -> Config:
    cfg = request.app.state.config
    if cfg is None:
        raise RuntimeError("app.state.config is not initialized")
    return cast(Config, cfg)


def get_upstream(request: Request) -> UpstreamClient:
    upstream = request.app.state.upstream
    if upstream is None:
        raise RuntimeError("app.state.upstream is not initialized")
    return cast(UpstreamClient, upstream)


ConfigDep = Annotated[Config, Depends(get_config)]
UpstreamDep = Annotated[UpstreamClient, Depends(get_upstream)]


async def read_payload(request: Request, config: ConfigDep) -> dict[str, Any]:
    """The request body as a JSON object with a non-empty string `model`.

    Reads the body once, stopping at `proxy.max_request_bytes`.

    Raises:
        RequestRejected: 413 above the limit; 400 for invalid JSON, a
            non-object body, or a missing, non-string or empty `model`.
    """
    limit = config.proxy.max_request_bytes
    declared = request.headers.get("content-length", "")
    if is_ascii_digits(declared) and int(declared) > limit:
        raise _too_large(limit)
    parts: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise _too_large(limit)
        parts.append(chunk)
    try:
        payload = orjson.loads(b"".join(parts))
    except orjson.JSONDecodeError:
        raise RequestRejected(
            400, "request body is not valid JSON", log_error="invalid_request"
        ) from None
    if not isinstance(payload, dict):
        raise RequestRejected(
            400, "request body must be a JSON object", log_error="invalid_request"
        )
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise RequestRejected(
            400,
            "'model' is required and must be a non-empty string",
            param="model",
            log_error="invalid_request",
        )
    return cast(dict[str, Any], payload)


def _too_large(limit: int) -> RequestRejected:
    return RequestRejected(
        413,
        f"request body is larger than {limit} bytes, this proxy's proxy.max_request_bytes",
        log_error="request_too_large",
    )


PayloadDep = Annotated[dict[str, Any], Depends(read_payload)]
