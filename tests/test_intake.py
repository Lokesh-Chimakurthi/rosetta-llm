"""Request intake: body size cap, JSON object, `model`, and app-level error envelopes."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from typing import Any

import orjson
import pytest
from fastapi.testclient import TestClient

from rosetta.app import create_app
from rosetta.config import Config
from rosetta.upstream import UpstreamClient
from tests.support.upstream import FakeUpstream, build_client

_LIMIT = 256
_CONFIG: dict[str, Any] = {
    "proxy": {"max_request_bytes": _LIMIT},
    "providers": {"abc": {"format": "openai_chat", "base_url": "https://upstream.test/v1"}},
    "models": {"abc/m1": {}},
}
_ROUTES = ["/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/v1/responses"]
_CHAT_COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-up",
    "object": "chat.completion",
    "model": "m1",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _expected(path: str, rid: str, kind: str, message: str, param: str | None) -> Any:
    if path.startswith("/v1/messages"):
        return {"type": "error", "error": {"type": kind, "message": message}, "request_id": rid}
    if path == "/v1/responses" and kind == "invalid_request_error":
        kind = "invalid_request"
    return {"error": {"message": message, "type": kind, "code": None, "param": param}}


def _padded(size: int) -> bytes:
    """A valid JSON object with a `model` of exactly `size` bytes."""
    skeleton = orjson.dumps({"model": "abc/m1", "pad": ""})
    return orjson.dumps({"model": "abc/m1", "pad": "x" * (size - len(skeleton))})


_TOO_LARGE = f"request body is larger than {_LIMIT} bytes, this proxy's proxy.max_request_bytes"
_MODEL = "'model' is required and must be a non-empty string"


@pytest.mark.parametrize("path", _ROUTES)
@pytest.mark.parametrize(
    ("content", "status", "kind", "message", "param"),
    [
        (b"{not json", 400, "invalid_request_error", "request body is not valid JSON", None),
        (b"", 400, "invalid_request_error", "request body is not valid JSON", None),
        (b'["abc/m1"]', 400, "invalid_request_error", "request body must be a JSON object", None),
        (b'{"messages": []}', 400, "invalid_request_error", _MODEL, "model"),
        (b'{"model": 7}', 400, "invalid_request_error", _MODEL, "model"),
        (b'{"model": ""}', 400, "invalid_request_error", _MODEL, "model"),
        (_padded(_LIMIT + 1), 413, "request_too_large", _TOO_LARGE, None),
    ],
    ids=[
        "invalid-json",
        "empty",
        "array",
        "no-model",
        "model-not-string",
        "empty-model",
        "too-large",
    ],
)
def test_malformed_body_gets_the_documented_status_and_envelope(
    path: str, content: bytes, status: int, kind: str, message: str, param: str | None
) -> None:
    fake = FakeUpstream()
    with build_client(_CONFIG, fake) as c:
        r = c.post(path, content=content, headers={"content-type": "application/json"})
    assert r.status_code == status
    if kind == "request_too_large" and not path.startswith("/v1/messages"):
        kind = "invalid_request_error"
    assert r.json() == _expected(path, r.headers["x-request-id"], kind, message, param)
    assert fake.requests == []


def test_body_of_exactly_the_limit_is_accepted() -> None:
    fake = FakeUpstream()
    fake.add_json("abc", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    body = _padded(_LIMIT)
    assert len(body) == _LIMIT
    with build_client(_CONFIG, fake) as c:
        r = c.post("/v1/chat/completions", content=body)
    assert r.status_code == 200


def test_chunked_body_over_the_limit_is_a_413_without_content_length() -> None:
    def chunks() -> Iterator[bytes]:
        body = _padded(_LIMIT + 1)
        yield body[:100]
        yield body[100:]

    fake = FakeUpstream()
    with build_client(_CONFIG, fake) as c:
        r = c.post("/v1/chat/completions", content=chunks())
    assert "content-length" not in {k.lower() for k in r.request.headers}
    assert r.status_code == 413
    assert fake.requests == []


def test_passthrough_forwards_the_body_with_only_model_changed() -> None:
    fake = FakeUpstream()
    fake.add_json("abc", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    sent = {
        "model": "abc/m1",
        "messages": [{"role": "user", "content": "hi"}],
        "vendor_extension": {"nested": [1, 2.5, None]},
        # Not JSON true, so not a stream; the upstream decides whether it is valid.
        "stream": "false",
    }
    with build_client(_CONFIG, fake) as c:
        r = c.post("/v1/chat/completions", json=sent)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert fake.requests[-1].json() == {**sent, "model": "m1"}


@pytest.mark.parametrize(
    ("method", "path", "headers", "status", "expected_error"),
    [
        (
            "GET",
            "/v1/nope",
            {},
            404,
            {"type": "not_found_error", "message": "no endpoint at /v1/nope; /docs lists the API"},
        ),
        (
            "POST",
            "/v1/messages/nope",
            {},
            404,
            {
                "type": "not_found_error",
                "message": "no endpoint at /v1/messages/nope; /docs lists the API",
            },
        ),
        (
            "GET",
            "/v1/chat/completions",
            {},
            405,
            {
                "type": "invalid_request_error",
                "message": "GET is not allowed on /v1/chat/completions",
            },
        ),
        (
            "GET",
            "/v1/models?limit=0",
            {"anthropic-version": "2023-06-01"},
            400,
            {
                "type": "invalid_request_error",
                "message": "query parameter 'limit': Input should be greater than or equal to 1",
            },
        ),
    ],
)
def test_routing_and_query_errors_use_the_path_envelope(
    method: str, path: str, headers: dict[str, str], status: int, expected_error: dict[str, Any]
) -> None:
    with build_client(_CONFIG, FakeUpstream()) as c:
        r = c.request(method, path, headers=headers)
    assert r.status_code == status
    body = r.json()
    if path.startswith("/v1/messages") or "anthropic-version" in headers:
        assert body == {
            "type": "error",
            "error": expected_error,
            "request_id": r.headers["x-request-id"],
        }
    else:
        param = "limit" if status == 400 else None
        assert body == {"error": {**expected_error, "code": None, "param": param}}
    if status == 405:
        assert r.headers["allow"] == "POST"


def test_unhandled_exception_is_a_500_without_exception_text() -> None:
    cfg = Config.model_validate(_CONFIG)
    fake = FakeUpstream()
    fake.bind(cfg)
    fake.add_error("abc", "POST", "/chat/completions", RuntimeError("secret-host.test exploded"))
    app = create_app(cfg, upstream=UpstreamClient(cfg, transport=fake))
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/v1/chat/completions", json={"model": "abc/m1", "messages": []})
    assert r.status_code == 500
    assert r.json() == {
        "error": {
            "message": "internal error in Rosetta; the server log has the details",
            "type": "server_error",
            "code": None,
            "param": None,
        }
    }


@pytest.mark.parametrize(
    ("path", "reference"),
    [
        ("/v1/messages", "https://platform.claude.com/docs/en/api/messages"),
        ("/v1/messages/count_tokens", "https://platform.claude.com/docs/en/api/messages"),
        ("/v1/chat/completions", "https://platform.openai.com/docs/api-reference/chat"),
        ("/v1/responses", "https://platform.openai.com/docs/api-reference/responses"),
    ],
)
def test_request_body_is_documented_in_openapi(path: str, reference: str) -> None:
    with build_client(_CONFIG, FakeUpstream()) as c:
        spec = c.get("/openapi.json").json()
    body = spec["paths"][path]["post"]["requestBody"]
    schema = body["content"]["application/json"]["schema"]
    assert reference in body["description"]
    assert set(schema["properties"]) == {"model", "stream"}
    assert schema["required"] == ["model"]
    assert schema["additionalProperties"] is True


async def test_declared_content_length_over_the_limit_is_a_413_before_reading() -> None:
    cfg = Config.model_validate(_CONFIG)
    app = create_app(cfg, upstream=UpstreamClient(cfg, transport=FakeUpstream()))
    reads = 0

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b'{"model": "abc/m1"}', "more_body": False}

    sent: list[MutableMapping[str, Any]] = []

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(_LIMIT + 1).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 7860),
    }
    await app(scope, receive, send)
    assert sent[0]["status"] == 413
    assert reads == 0


def test_openapi_never_documents_fastapis_validation_error() -> None:
    with build_client(_CONFIG, FakeUpstream()) as c:
        spec = c.get("/openapi.json").json()
    documented = {
        (path, method): set(op["responses"])
        for path, item in spec["paths"].items()
        for method, op in item.items()
    }
    assert [key for key, statuses in documented.items() if "422" in statuses] == []
    assert "HTTPValidationError" not in spec["components"]["schemas"]
    assert "400" in documented[("/v1/models", "get")]
