"""Error statuses, envelopes and upstream error translation, through the HTTP surface."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx2
import orjson
import pytest

from rosetta.config import Format
from rosetta.errors import error_type_for, upstream_error_status, upstream_headers
from rosetta.sse import MAX_EVENT_BYTES, EventTooLarge
from tests.support.contracts import parse_sse
from tests.support.upstream import FakeUpstream, build_client

_CONFIG: dict[str, Any] = {
    "providers": {
        "chat": {"format": "openai_chat", "base_url": "https://chat.test/v1"},
        "anth": {"format": "anthropic", "base_url": "https://anth.test/v1"},
        "resp": {"format": "openai_responses", "base_url": "https://resp.test/v1"},
    },
    "models": {"chat/m": {}, "anth/m": {}, "resp/m": {}},
}
_UPSTREAM_PATH = {"chat": "/chat/completions", "anth": "/messages", "resp": "/responses"}
_INBOUND: dict[Format, tuple[str, dict[str, Any]]] = {
    "anthropic": (
        "/v1/messages",
        {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    ),
    "openai_chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    "openai_responses": ("/v1/responses", {"input": "hi"}),
}


def _openai_error(message: str, code: str | None = None, param: str | None = None) -> Any:
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": code,
            "param": param,
        }
    }


def _anthropic_error(kind: str, message: str) -> Any:
    return {"type": "error", "error": {"type": kind, "message": message}}


def _post(fake: FakeUpstream, provider: str, inbound: Format) -> httpx2.Response:
    path, body = _INBOUND[inbound]
    with build_client(_CONFIG, fake) as c:
        return c.post(path, json={**body, "model": f"{provider}/m"})


_GPT_OVERFLOW = "This model's maximum context length is 8192 tokens. However, you requested 9000."
_CLAUDE_OVERFLOW = "prompt is too long: 210000 tokens > 200000 maximum"


@pytest.mark.parametrize(
    ("provider", "status", "upstream_body", "inbound", "expected_status", "expected_error"),
    [
        (
            "chat",
            400,
            _openai_error(_GPT_OVERFLOW, "context_length_exceeded", "messages"),
            "anthropic",
            400,
            {"type": "invalid_request_error", "message": "prompt is too long: " + _GPT_OVERFLOW},
        ),
        (
            # The code alone qualifies, and Anthropic clients only compact on a 400.
            "chat",
            413,
            _openai_error("Request too large", "context_length_exceeded"),
            "anthropic",
            400,
            {"type": "invalid_request_error", "message": "prompt is too long: Request too large"},
        ),
        (
            "anth",
            400,
            _anthropic_error("invalid_request_error", _CLAUDE_OVERFLOW),
            "openai_chat",
            400,
            {
                "type": "invalid_request_error",
                "message": _CLAUDE_OVERFLOW,
                "code": "context_length_exceeded",
                "param": "messages",
            },
        ),
        (
            "anth",
            400,
            _anthropic_error("invalid_request_error", _CLAUDE_OVERFLOW),
            "openai_responses",
            400,
            {
                "type": "invalid_request",
                "message": _CLAUDE_OVERFLOW,
                "code": "context_length_exceeded",
                "param": "input",
            },
        ),
        (
            # Amazon Bedrock's wording, as LiteLLM relays it.
            "chat",
            400,
            _openai_error("Input is too long for requested model."),
            "anthropic",
            400,
            {
                "type": "invalid_request_error",
                "message": "prompt is too long: Input is too long for requested model.",
            },
        ),
        (
            # Gemini's wording.
            "chat",
            400,
            _openai_error(
                "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576)."
            ),
            "anthropic",
            400,
            {
                "type": "invalid_request_error",
                "message": "prompt is too long: The input token count (1200000) exceeds the "
                "maximum number of tokens allowed (1048576).",
            },
        ),
        (
            # Already Anthropic's wording (an OpenAI-shaped gateway in front of Claude).
            "chat",
            400,
            _openai_error("prompt is too long: 210000 tokens > 200000 maximum"),
            "anthropic",
            400,
            {"type": "invalid_request_error", "message": _CLAUDE_OVERFLOW},
        ),
        (
            # Token wording on a 429 is a rate limit, not an overflow.
            "chat",
            429,
            _openai_error("Too many tokens per minute", "rate_limit_exceeded"),
            "anthropic",
            429,
            {"type": "rate_limit_error", "message": "Too many tokens per minute"},
        ),
        (
            "chat",
            400,
            _openai_error("Invalid value for 'temperature'", "invalid_value", "temperature"),
            "openai_responses",
            400,
            {
                "type": "invalid_request",
                "message": "Invalid value for 'temperature'",
                "code": "invalid_value",
                "param": "temperature",
            },
        ),
        (
            "anth",
            529,
            _anthropic_error("overloaded_error", "Overloaded"),
            "openai_chat",
            529,
            {"type": "server_error", "message": "Overloaded", "code": None, "param": None},
        ),
        (
            "resp",
            404,
            _openai_error("The model 'm' does not exist", "model_not_found", "model"),
            "anthropic",
            404,
            {"type": "not_found_error", "message": "The model 'm' does not exist"},
        ),
    ],
)
def test_translated_upstream_error_keeps_status_and_wording(
    provider: str,
    status: int,
    upstream_body: Any,
    inbound: Format,
    expected_status: int,
    expected_error: dict[str, Any],
) -> None:
    fake = FakeUpstream()
    fake.add_json(provider, "POST", _UPSTREAM_PATH[provider], status, upstream_body)
    r = _post(fake, provider, inbound)
    assert r.status_code == expected_status
    if inbound == "anthropic":
        assert r.json() == {
            "type": "error",
            "error": expected_error,
            "request_id": r.headers["x-request-id"],
        }
    else:
        assert r.json() == {"error": expected_error}


def test_anthropic_envelope_carries_the_upstream_request_id() -> None:
    fake = FakeUpstream()
    fake.add_json(
        "chat", "POST", "/chat/completions", 500, _openai_error("boom"), {"request-id": "req_up"}
    )
    r = _post(fake, "chat", "anthropic")
    assert r.status_code == 500
    assert r.json() == {
        "type": "error",
        "error": {"type": "api_error", "message": "boom"},
        "request_id": "req_up",
    }


def test_non_json_upstream_error_shows_the_first_512_characters() -> None:
    fake = FakeUpstream()
    fake.add_sse("resp", "/responses", b"<" + b"x" * 600, status=502)
    r = _post(fake, "resp", "openai_chat")
    assert r.status_code == 502
    assert r.json()["error"] == {
        "type": "server_error",
        "message": "<" + "x" * 511,
        "code": None,
        "param": None,
    }


def test_passthrough_error_is_returned_byte_for_byte() -> None:
    # Spacing and key order no serializer would reproduce.
    upstream = b'{"error": {"message": "Number of request tokens has exceeded your limit",\n  "type": "rate_limit_error"}, "type": "error"}'
    fake = FakeUpstream()
    fake.add_sse(
        "anth", "/messages", upstream, status=429, headers={"content-type": "application/json"}
    )
    r = _post(fake, "anth", "anthropic")
    assert r.status_code == 429
    assert r.content == upstream


def test_untranslatable_request_is_a_400_naming_only_the_direction() -> None:
    path, body = _INBOUND["anthropic"]
    messages = []
    for broken in ({"messages": "SECRETVALUE"}, {"max_tokens": "SECRETVALUE"}):
        fake = FakeUpstream()
        with build_client(_CONFIG, fake) as c:
            r = c.post(path, json={**body, **broken, "model": "chat/m"})
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "invalid_request_error"
        messages.append(r.json()["error"]["message"])
        assert fake.requests == []
    assert messages[0] == messages[1]
    assert "SECRETVALUE" not in messages[0]
    assert "request" in messages[0]


def test_malformed_retry_after_on_a_stream_still_streams_and_closes() -> None:
    fake = FakeUpstream()
    # "²" as UTF-8 bytes, the way a misbehaving upstream sends it.
    fake.add_sse("chat", "/chat/completions", "text", headers={"retry-after": "²".encode()})
    path, body = _INBOUND["openai_chat"]
    with build_client(_CONFIG, fake) as c:
        r = c.post(path, json={**body, "model": "chat/m", "stream": True})
    assert r.status_code == 200
    assert "retry-after" not in r.headers
    assert fake.streams_opened == fake.streams_closed == 1


@pytest.mark.parametrize(
    ("exc", "provider", "inbound", "status", "error"),
    [
        (
            httpx2.ReadTimeout("read timed out at https://secret-host.test"),
            "chat",
            "anthropic",
            504,
            {"type": "timeout_error", "message": "upstream provider 'chat' timed out"},
        ),
        (
            httpx2.ReadTimeout("read timed out at https://secret-host.test"),
            "chat",
            "openai_chat",
            504,
            {
                "type": "server_error",
                "message": "upstream provider 'chat' timed out",
                "code": None,
                "param": None,
            },
        ),
        (
            httpx2.ConnectError("connect to https://secret-host.test failed"),
            "anth",
            "anthropic",
            502,
            {"type": "api_error", "message": "upstream provider 'anth' connection failed"},
        ),
    ],
)
def test_transport_failure_status_and_message(
    exc: Exception, provider: str, inbound: Format, status: int, error: dict[str, Any]
) -> None:
    fake = FakeUpstream()
    fake.add_error(provider, "POST", _UPSTREAM_PATH[provider], exc)
    r = _post(fake, provider, inbound)
    assert r.status_code == status
    assert r.json()["error"] == error


def test_untranslatable_upstream_response_is_a_502_naming_only_the_direction() -> None:
    messages = []
    for broken in ({"choices": "not-a-list"}, {"choices": [{"message": 7}]}):
        fake = FakeUpstream()
        fake.add_json("chat", "POST", "/chat/completions", 200, broken)
        r = _post(fake, "chat", "anthropic")
        assert r.status_code == 502
        assert r.json()["error"]["type"] == "api_error"
        messages.append(r.json()["error"]["message"])
    # Two different failures, one message: no exception text reaches the client.
    assert messages[0] == messages[1]
    assert "response" in messages[0]


@pytest.mark.parametrize(
    ("fmt", "status", "expected"),
    [
        ("anthropic", 413, "request_too_large"),
        ("anthropic", 418, "invalid_request_error"),
        ("anthropic", 503, "api_error"),
        ("anthropic", 529, "overloaded_error"),
        ("openai_chat", 413, "invalid_request_error"),
        ("openai_chat", 503, "server_error"),
        ("openai_responses", 404, "not_found"),
        ("openai_responses", 429, "too_many_requests"),
        ("openai_responses", 418, "invalid_request"),
    ],
)
def test_error_type_for_status(fmt: Format, status: int, expected: str) -> None:
    assert error_type_for(fmt, status) == expected


@pytest.mark.parametrize(
    ("codes", "status"),
    [
        (("rate_limit_exceeded",), 429),
        # OpenAI's 429 body: code rate_limit_exceeded, type "requests" (not an error kind).
        (("rate_limit_exceeded", "requests"), 429),
        ((None, "overloaded_error"), 529),
        (("brand_new_code", "invalid_prompt"), 400),
        (("vector_store_timeout",), 504),
        (("brand_new_code",), 502),
        ((), 502),
    ],
)
def test_upstream_error_status_is_the_first_recognized_code(
    codes: tuple[object, ...], status: int
) -> None:
    assert upstream_error_status(*codes) == status


def _responses_failure(code: str) -> bytes:
    events = [
        {"type": "response.created", "response": {"id": "resp_1", "model": "gpt"}},
        {
            "type": "response.failed",
            "response": {"status": "failed", "error": {"code": code, "message": "Slow down."}},
        },
    ]
    return b"".join(b"data: " + orjson.dumps(e) + b"\n\n" for e in events)


@pytest.mark.parametrize(
    ("inbound", "kind"),
    [("anthropic", "rate_limit_error"), ("openai_chat", "rate_limit_error")],
)
def test_stream_failure_reaches_the_client_in_its_own_error_vocabulary(
    inbound: Format, kind: str
) -> None:
    fake = FakeUpstream()
    fake.add_sse("resp", "/responses", _responses_failure("rate_limit_exceeded"))
    path, body = _INBOUND[inbound]
    with (
        build_client(_CONFIG, fake) as c,
        c.stream("POST", path, json={**body, "model": "resp/m", "stream": True}) as r,
    ):
        raw = b"".join(r.iter_bytes())
    error = orjson.loads(parse_sse(raw)[-1].data)["error"]
    assert (error["type"], error["message"]) == (kind, "Slow down.")


def test_chat_stream_error_given_as_a_string_keeps_its_message() -> None:
    fake = FakeUpstream()
    fake.add_sse(
        "chat",
        "/chat/completions",
        b'data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n'
        b'data: {"error":"upstream overloaded"}\n\n',
    )
    path, body = _INBOUND["anthropic"]
    with (
        build_client(_CONFIG, fake) as c,
        c.stream("POST", path, json={**body, "model": "chat/m", "stream": True}) as r,
    ):
        raw = b"".join(r.iter_bytes())
    error = orjson.loads(parse_sse(raw)[-1].data)["error"]
    assert (error["type"], error["message"]) == ("api_error", "upstream overloaded")


def test_an_oversized_upstream_event_ends_the_stream_with_an_error() -> None:
    fake = FakeUpstream()
    fake.add_sse("chat", "/chat/completions", b"data: " + b"x" * MAX_EVENT_BYTES + b"\n\n")
    path, body = _INBOUND["anthropic"]
    with (
        build_client(_CONFIG, fake) as c,
        c.stream("POST", path, json={**body, "model": "chat/m", "stream": True}) as r,
    ):
        raw = b"".join(r.iter_bytes())
    error = orjson.loads(parse_sse(raw)[-1].data)["error"]
    assert (error["type"], error["message"]) == ("api_error", str(EventTooLarge()))
    assert fake.streams_closed == 1


_NOW = datetime(2026, 12, 13, 12, 0, 0, 700_000, tzinfo=UTC)


@pytest.mark.parametrize(
    ("upstream", "expected"),
    [
        (
            {
                "request-id": "req_1",
                "x-should-retry": "false",
                "anthropic-ratelimit-unified-status": "allowed",
                "anthropic-priority-input-tokens-limit": "100",
                "x-ratelimit-remaining-requests": "41",
                "content-type": "application/json",
                "content-length": "12",
                "set-cookie": "s=1",
                "server": "envoy",
            },
            {
                "request-id": "req_1",
                "x-should-retry": "false",
                "anthropic-ratelimit-unified-status": "allowed",
                "anthropic-priority-input-tokens-limit": "100",
                "x-ratelimit-remaining-requests": "41",
            },
        ),
        ({"x-request-id": "up-9"}, {"x-upstream-request-id": "up-9"}),
        ({"retry-after": "7"}, {"retry-after": "7"}),
        # 29.3 s away: ceil, not round or floor.
        ({"retry-after": "Sun, 13 Dec 2026 12:00:30 GMT"}, {"retry-after": "30"}),
        ({"retry-after": "Sun, 13 Dec 2026 11:59:00 GMT"}, {"retry-after": "0"}),
        ({"retry-after-ms": "1200"}, {"retry-after": "2"}),
        ({"retry-after": "3", "retry-after-ms": "9000"}, {"retry-after": "3"}),
        ({"retry-after": "soon"}, {}),
        # RFC 9110 §5.6.7: asctime dates are GMT and must be accepted.
        ({"retry-after": "Sun Dec 13 12:00:30 2026"}, {"retry-after": "30"}),
        # RFC 9110 DIGIT is ASCII only; Python's isdigit() also accepts "²".
        ({"retry-after": "²"}, {}),
    ],
    ids=[
        "allowlist",
        "upstream-request-id",
        "seconds",
        "date",
        "past-date",
        "ms",
        "ms-ignored",
        "unreadable",
        "asctime-date",
        "non-ascii-digit",
    ],
)
def test_upstream_headers_a_client_receives(
    upstream: dict[str, str], expected: dict[str, str]
) -> None:
    assert upstream_headers(upstream, now=_NOW) == expected


_LIMIT_HEADERS = {
    "x-ratelimit-remaining-requests": "41",
    "anthropic-ratelimit-unified-status": "allowed",
    "x-request-id": "up-123",
}
_RETRY_HEADERS = {"retry-after": "7", "x-should-retry": "true"}
_RATE_LIMITED = _openai_error("slow down", "rate_limit_exceeded")


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize(
    "inbound", ["openai_chat", "anthropic"], ids=["passthrough", "translated"]
)
@pytest.mark.parametrize("ok", [True, False], ids=["success", "error"])
def test_upstream_headers_reach_every_client_response(
    stream: bool, inbound: Format, ok: bool
) -> None:
    fake = FakeUpstream()
    headers = _LIMIT_HEADERS if ok else {**_LIMIT_HEADERS, **_RETRY_HEADERS}
    status = 200 if ok else 429
    if stream:
        body: Any = "text" if ok else orjson.dumps(_RATE_LIMITED)
        fake.add_sse("chat", "/chat/completions", body, status=status, headers=headers)
    else:
        body = _CHAT_OK if ok else _RATE_LIMITED
        fake.add_json("chat", "POST", "/chat/completions", status, body, headers)
    path, request_body = _INBOUND[inbound]
    with build_client(_CONFIG, fake) as c:
        r = c.post(path, json={**request_body, "model": "chat/m", "stream": stream})
    assert r.status_code == status
    expected = {
        "x-ratelimit-remaining-requests": "41",
        "anthropic-ratelimit-unified-status": "allowed",
        "x-upstream-request-id": "up-123",
    }
    if not ok:
        expected |= _RETRY_HEADERS
    assert {k: r.headers.get(k) for k in expected} == expected
    assert r.headers["x-request-id"] != "up-123"
    if not ok and inbound == "openai_chat":
        assert r.content == orjson.dumps(_RATE_LIMITED)


_CHAT_OK: dict[str, Any] = {
    "id": "chatcmpl-up",
    "object": "chat.completion",
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
