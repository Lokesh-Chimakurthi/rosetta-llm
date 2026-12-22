"""End-to-end smoke tests via FastAPI TestClient with an in-memory upstream."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from anthropic.types import ModelInfo
from fastapi.testclient import TestClient

from tests.support.contracts import parse_sse, validate_anthropic_stream
from tests.support.upstream import FakeUpstream, build_client, load_fixture

_CONFIG: dict[str, Any] = {
    "providers": {
        "abc": {
            "format": "openai_chat",
            "base_url": "https://upstream.test/v1",
            "api_key": "sk-up",
        },
        "anth": {
            "format": "anthropic",
            "base_url": "https://anth.test/v1",
            "api_key": "sk-up",
        },
    },
    "models": {"abc/m1": {}, "anth/claude": {}},
}

_CHAT_COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-up",
    "object": "chat.completion",
    "model": "m1",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _parse_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    """Split a rendered Anthropic SSE byte stream into (event_name, payload) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.split(b"\n\n"):
        if not block.strip():
            continue
        name, data_str = "", ""
        for line in block.decode().split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data_str = line[5:].lstrip()
        events.append((name, json.loads(data_str)))
    return events


@pytest.fixture
def fake() -> FakeUpstream:
    return FakeUpstream()


@pytest.fixture
def client(fake: FakeUpstream) -> Iterator[TestClient]:
    with build_client(_CONFIG, fake) as c:
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_models_static(client: TestClient) -> None:
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()
    ids = sorted(m["id"] for m in data["data"])
    assert ids == ["abc/m1", "anth/claude"]


def test_count_tokens_local(client: TestClient) -> None:
    body = {"model": "abc/m1", "messages": [{"role": "user", "content": "hello world"}]}
    r = client.post("/v1/messages/count_tokens", json=body)
    assert r.status_code == 200
    assert r.json()["input_tokens"] >= 1


def test_chat_completions_passthrough(client: TestClient, fake: FakeUpstream) -> None:
    fake.add_json("abc", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    r = client.post(
        "/v1/chat/completions",
        json={"model": "abc/m1", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert r.json() == _CHAT_COMPLETION
    assert fake.requests[-1].json()["model"] == "m1"


def test_anthropic_to_chat_translation(client: TestClient, fake: FakeUpstream) -> None:
    """Anthropic /v1/messages → openai_chat provider should translate both ways."""
    upstream_resp = {
        **_CHAT_COMPLETION,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello back"},
                "finish_reason": "stop",
            }
        ],
    }
    fake.add_json("abc", "POST", "/chat/completions", 200, upstream_resp)
    r = client.post(
        "/v1/messages",
        json={
            "model": "abc/m1",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert [(q.provider_key, q.path) for q in fake.requests] == [("abc", "/chat/completions")]
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["content"][0]["text"] == "hello back"
    assert body["stop_reason"] == "end_turn"


_OPENAI_NOT_FOUND = {"type": "invalid_request_error", "code": "model_not_found", "param": "model"}


@pytest.mark.parametrize(
    ("path", "body", "error"),
    [
        (
            "/v1/messages",
            {"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
            {"type": "not_found_error"},
        ),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            _OPENAI_NOT_FOUND,
        ),
        ("/v1/responses", {"input": "hi"}, _OPENAI_NOT_FOUND),
    ],
)
def test_unknown_model_is_404_in_the_inbound_envelope(
    client: TestClient,
    fake: FakeUpstream,
    path: str,
    body: dict[str, Any],
    error: dict[str, Any],
) -> None:
    r = client.post(path, json={**body, "model": "ghost/missing"})
    assert r.status_code == 404
    payload = r.json()
    message = payload["error"]["message"]
    anthropic = path == "/v1/messages"
    expected_error = {**error, "message": message}
    assert payload == (
        {"type": "error", "error": expected_error, "request_id": r.headers["x-request-id"]}
        if anthropic
        else {"error": expected_error}
    )
    for remedy in ("'<provider>/<model>'", "[aliases]", "default_provider"):
        assert remedy in message
    assert fake.requests == []


def test_upstream_error_passthrough_format(client: TestClient, fake: FakeUpstream) -> None:
    """Upstream 4xx should be wrapped in inbound-format error envelope when translating."""
    fake.add_json("abc", "POST", "/chat/completions", 429, {"error": {"message": "rate limited"}})
    r = client.post(
        "/v1/messages",
        json={
            "model": "abc/m1",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r.status_code == 429
    body = r.json()
    # Must be Anthropic-shaped because /v1/messages was hit.
    assert body["type"] == "error"
    assert body["error"]["message"] == "rate limited"


def test_auth_required_when_configured(fake: FakeUpstream) -> None:
    config = {**_CONFIG, "proxy": {"api_keys": ["sk-proxy"]}}
    fake.add_json("abc", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    with build_client(config, fake) as c:
        r = c.post("/v1/chat/completions", json={"model": "abc/m1", "messages": []})
        assert r.status_code == 401
        r = c.post(
            "/v1/chat/completions",
            json={"model": "abc/m1", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer sk-proxy"},
        )
        assert r.status_code == 200


def test_chat_stream_passthrough(client: TestClient, fake: FakeUpstream) -> None:
    upstream_sse = (
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    fake.add_sse("abc", "/chat/completions", upstream_sse)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "abc/m1",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ) as r:
        chunks = b"".join(r.iter_bytes())
    assert chunks == upstream_sse


def test_anthropic_stream_translation_carries_usage(
    client: TestClient, fake: FakeUpstream
) -> None:
    """Anthropic-inbound streaming translation: one usage-bearing terminal message_delta."""
    upstream_sse = (
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":5,"cache_write_tokens":0}}}\n\n'
        b"data: [DONE]\n\n"
    )
    fake.add_sse("abc", "/chat/completions", upstream_sse)
    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "abc/m1",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ) as r:
        body = b"".join(r.iter_bytes())

    # The upstream saw the ask for usage.
    sent = fake.requests[-1].json()
    assert sent["stream_options"] == {"include_usage": True}

    events = _parse_sse(body)
    names = [name for name, _ in events]
    assert names.count("message_delta") == 1
    delta_idx = names.index("message_delta")
    assert names[delta_idx + 1] == "message_stop"

    usage = events[delta_idx][1]["usage"]
    assert usage["input_tokens"] > 0
    assert usage["output_tokens"] > 0
    assert usage["cache_read_input_tokens"] == 5

    start = next(data for name, data in events if name == "message_start")
    assert start["message"]["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def test_anthropic_stream_translation_plain_usage_no_cache(
    client: TestClient, fake: FakeUpstream
) -> None:
    """Plain case: no cached tokens — input_tokens passes through unchanged."""
    upstream_sse = (
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}\n\n'
        b'data: {"id":"x","object":"chat.completion.chunk","model":"m1","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}\n\n'
        b"data: [DONE]\n\n"
    )
    fake.add_sse("abc", "/chat/completions", upstream_sse)
    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "abc/m1",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ) as r:
        body = b"".join(r.iter_bytes())

    events = _parse_sse(body)
    names = [name for name, _ in events]
    assert names.count("message_delta") == 1
    delta_idx = names.index("message_delta")
    assert names[delta_idx + 1] == "message_stop"

    usage = events[delta_idx][1]["usage"]
    assert usage["input_tokens"] == 7
    assert usage["output_tokens"] == 3
    assert usage.get("cache_read_input_tokens", 0) == 0


def test_env_resolved_custom_header_reaches_upstream(
    fake: FakeUpstream, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A header declared via extra_headers_env must be sent upstream after env resolution."""
    monkeypatch.setenv("ABC_SECRET_HEADER", "secret-from-env")
    config = {
        "providers": {
            "abc": {
                **_CONFIG["providers"]["abc"],
                "extra_headers": {"X-Literal-Header": "literal-val"},
                "extra_headers_env": {"X-Secret-Header": "ABC_SECRET_HEADER"},
            },
        },
    }
    fake.add_json("abc", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    with build_client(config, fake) as c:
        r = c.post(
            "/v1/chat/completions",
            json={"model": "abc/m1", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200
    sent_headers = fake.requests[-1].headers
    assert sent_headers["x-secret-header"] == "secret-from-env"
    assert sent_headers["x-literal-header"] == "literal-val"


# Claude Code's auto mode review request, per
# https://docs.litellm.ai/blog/claude-code-server-side-auto-mode.
_REVIEW_BETA = "dangerous-tool-use-2026-09-03"
_SAFEGUARDS: list[dict[str, Any]] = [
    {"type": "dangerous_tool_use", "classifier_context": {"v": 1, "permission_mode": "auto"}}
]
_TOOL_USE_ID = "toolu_01V9Z5KXn3SU71Fzr5cquHLi"


def _review_request(model: str, *, stream: bool = False) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": 64,
        "stream": stream,
        "safeguards": _SAFEGUARDS,
        "messages": [{"role": "user", "content": "Run: echo hello"}],
    }


def test_auto_mode_review_passthrough_keeps_request_and_verdicts(
    client: TestClient, fake: FakeUpstream
) -> None:
    """Anthropic passthrough: safeguards and its beta reach the upstream; verdicts reach the client."""
    upstream_resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [
            {"type": "tool_use", "id": _TOOL_USE_ID, "name": "Bash", "input": {"command": "ls"}}
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 5},
        "safeguard_results": [
            {
                "type": "dangerous_tool_use",
                "status": {
                    "type": "available",
                    "tool_uses": {_TOOL_USE_ID: {"type": "evaluated", "outcome": "not_flagged"}},
                },
            }
        ],
    }
    fake.add_json("anth", "POST", "/messages", 200, upstream_resp)

    r = client.post(
        "/v1/messages",
        json=_review_request("anth/claude"),
        headers={"anthropic-beta": f"oauth-2025-04-20,{_REVIEW_BETA}"},
    )

    sent = fake.requests[-1]
    assert sent.json()["safeguards"] == _SAFEGUARDS
    assert sent.headers["anthropic-beta"] == f"oauth-2025-04-20,{_REVIEW_BETA}"
    assert r.status_code == 200
    assert r.json() == upstream_resp


def test_auto_mode_review_passthrough_stream_relays_final_delta_verbatim(
    client: TestClient, fake: FakeUpstream
) -> None:
    """The verdict rides on the last message_delta; passthrough must not drop or rewrite it."""
    fake.add_sse("anth", "/messages", "tool_call_safeguards", chunk_size=97)
    with client.stream(
        "POST",
        "/v1/messages",
        json=_review_request("anth/claude", stream=True),
        headers={"anthropic-beta": _REVIEW_BETA},
    ) as r:
        body = b"".join(r.iter_bytes())

    assert fake.requests[-1].json()["safeguards"] == _SAFEGUARDS
    assert body == load_fixture("anthropic", "tool_call_safeguards")
    validate_anthropic_stream(body)
    final_delta = [json.loads(ev.data) for ev in parse_sse(body) if ev.event == "message_delta"][
        -1
    ]
    verdicts = final_delta["delta"]["safeguard_results"][0]["status"]["tool_uses"]
    assert verdicts == {
        "toolu_01T1x1fJ34qAmk2tNTrN7Up6": {"type": "evaluated", "outcome": "not_flagged"}
    }


@pytest.mark.parametrize(
    ("fmt", "path", "fixture", "stop_reason"),
    [
        (fmt, path, name, stop)
        for fmt, path in (("openai_chat", "/chat/completions"), ("openai_responses", "/responses"))
        for name, stop in (
            ("text", "end_turn"),
            ("tool_call", "tool_use"),
            ("reasoning", "end_turn"),
        )
    ],
)
def test_translated_anthropic_stream_is_valid_for_every_upstream_fixture(
    fake: FakeUpstream, fmt: str, path: str, fixture: str, stop_reason: str
) -> None:
    """Dense block indices, one start and stop each, and the stop reason Claude Code acts on."""
    config = {
        "providers": {
            "up": {
                "format": fmt,
                "base_url": "https://up.test/v1",
                "api_key": "sk-up",
            }
        }
    }
    fake.add_sse("up", path, fixture)
    with (
        build_client(config, fake) as c,
        c.stream(
            "POST",
            "/v1/messages",
            json={
                "model": "up/m",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as r,
    ):
        body = b"".join(r.iter_bytes())
    validate_anthropic_stream(body)
    final_delta = [json.loads(ev.data) for ev in parse_sse(body) if ev.event == "message_delta"][
        -1
    ]
    assert final_delta["delta"]["stop_reason"] == stop_reason


def test_responses_server_state_to_other_format_is_a_400_with_the_remedy(
    client: TestClient, fake: FakeUpstream
) -> None:
    r = client.post(
        "/v1/responses",
        json={"model": "abc/m1", "input": "and then?", "previous_response_id": "resp_1"},
    )
    assert r.status_code == 400
    error = r.json()["error"]
    assert "full conversation in 'input'" in error["message"]
    assert (error["type"], error["code"], error["param"]) == (
        "invalid_request",
        "previous_response_not_found",
        "previous_response_id",
    )
    assert fake.requests == []


@pytest.mark.parametrize("stored", [True, False])
def test_responses_store_reaches_the_provider(stored: bool) -> None:
    fake = FakeUpstream()
    fake.add_sse("resp", "/responses", "text")
    provider = {
        "format": "openai_responses",
        "base_url": "https://resp.test/v1",
        "responses_store": stored,
    }
    body = {"model": "resp/m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    with build_client({"providers": {"resp": provider}}, fake) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert fake.requests[-1].json()["store"] is stored


_EPHEMERAL = {"type": "ephemeral"}
_HOUR = {"type": "ephemeral", "ttl": "1h"}

# Claude Code's breakpoint layout: system prompt, a tool, and the end of the
# latest turn, here a tool result after an assistant tool call.
_CACHED_MESSAGES: dict[str, Any] = {
    "max_tokens": 16,
    "system": [
        {"type": "text", "text": "billing header"},
        {"type": "text", "text": "You are Claude Code.", "cache_control": _HOUR},
    ],
    "tools": [
        {
            "name": "Read",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            "cache_control": _EPHEMERAL,
        }
    ],
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "read a.txt"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Read",
                    "input": {"path": "a.txt"},
                    "cache_control": _EPHEMERAL,
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "contents",
                    "cache_control": _EPHEMERAL,
                },
                {"type": "text", "text": "summarize", "cache_control": _EPHEMERAL},
            ],
        },
    ],
}


def _gateway_config(**provider: Any) -> dict[str, Any]:
    return {
        "providers": {
            "gw": {
                "format": "openai_chat",
                "base_url": "https://gw.test/v1",
                "api_key": "sk-up",
                "discover": True,
                **provider,
            }
        },
        "models": {"gw/gemini": {"forward_cache_control": False}},
    }


def _chat_body_for(model: str, **provider: Any) -> dict[str, Any]:
    fake = FakeUpstream()
    fake.add_json("gw", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    with build_client(_gateway_config(**provider), fake) as client:
        r = client.post("/v1/messages", json={**_CACHED_MESSAGES, "model": f"gw/{model}"})
    assert r.status_code == 200
    return fake.requests[-1].json()


def test_breakpoints_reach_chat_models_by_default() -> None:
    sent = _chat_body_for("claude-haiku")

    system, user, assistant, tool, user_text = sent["messages"]
    assert system == {
        "role": "system",
        "content": [
            {"type": "text", "text": "billing header"},
            {"type": "text", "text": "You are Claude Code.", "cache_control": _HOUR},
        ],
    }
    assert user == {"role": "user", "content": "read a.txt"}
    assert assistant["tool_calls"][0]["cache_control"] == _EPHEMERAL
    assert tool == {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": [{"type": "text", "text": "contents", "cache_control": _EPHEMERAL}],
    }
    assert user_text == {
        "role": "user",
        "content": [{"type": "text", "text": "summarize", "cache_control": _EPHEMERAL}],
    }
    assert sent["tools"][0]["cache_control"] == _EPHEMERAL


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        pytest.param("gemini", {}, id="model-opted-out"),
        pytest.param("claude-haiku", {"forward_cache_control": False}, id="provider-opted-out"),
        pytest.param(
            "gemini",
            {"forward_cache_control": True},
            id="model-overrides-provider",
        ),
    ],
)
def test_breakpoints_never_reach_an_opted_out_chat_model(
    model: str, provider: dict[str, Any]
) -> None:
    sent = _chat_body_for(model, **provider)

    assert "cache_control" not in json.dumps(sent)
    assert sent["messages"][0] == {
        "role": "system",
        "content": "billing header\n\nYou are Claude Code.",
    }
    assert sent["messages"][3]["content"] == "contents"


def test_model_entries_beside_wildcard_keep_discovery() -> None:
    fake = FakeUpstream()
    discovered = {"data": [{"id": "claude-haiku"}, {"id": "gemini"}]}
    fake.add_json("gw", "GET", "/models", 200, discovered)
    with build_client(_gateway_config(), fake) as client:
        ids = sorted(m["id"] for m in client.get("/v1/models").json()["data"])
    assert ids == ["gw/claude-haiku", "gw/gemini"]


def test_model_token_limits_are_sent_only_when_the_upstream_states_them() -> None:
    fake = FakeUpstream()
    discovered = {"data": [{"id": "sized", "max_input_tokens": 1000}, {"id": "unsized"}]}
    fake.add_json("gw", "GET", "/models", 200, discovered)
    config = _gateway_config()
    config["providers"]["local"] = {"format": "openai_chat", "base_url": "http://local.test/v1"}
    config["models"]["local/static"] = {}
    headers = {"anthropic-version": "2023-06-01"}
    with build_client(config, fake) as client:
        anthropic = client.get("/v1/models", headers=headers).json()["data"]
        openai = client.get("/v1/models").json()["data"]
    limits = ("max_input_tokens", "max_tokens", "context_length")

    def stated(models: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        return {m["id"]: {k: m[k] for k in limits if k in m} for m in models}

    assert stated(anthropic) == {
        "gw/sized": {"max_input_tokens": 1000},
        "gw/unsized": {},
        "local/static": {},
    }
    assert stated(openai) == {
        "gw/sized": {"context_length": 1000},
        "gw/unsized": {},
        "local/static": {},
    }


def test_anthropic_model_page_carries_lifecycle_and_passes_the_sdk_schema() -> None:
    fake = FakeUpstream()
    old = {
        "id": "old",
        "lifecycle": "deprecated",
        "deprecated_at": "2026-06-01T00:00:00Z",
        "retires_at": "2027-06-01T00:00:00Z",
    }
    fake.add_json("gw", "GET", "/models", 200, {"data": [old, {"id": "new"}]})
    config = _gateway_config()
    config["providers"]["local"] = {"format": "openai_chat", "base_url": "http://local.test/v1"}
    config["models"]["local/static"] = {}
    with build_client(config, fake) as client:
        page = client.get("/v1/models", headers={"anthropic-version": "2023-06-01"}).json()
    for model in page["data"]:
        ModelInfo.model_validate(model)
    dates = ("deprecated_at", "retires_at")
    assert {m["id"]: (m["lifecycle"], *(m.get(d) for d in dates)) for m in page["data"]} == {
        "gw/old": ("deprecated", "2026-06-01T00:00:00Z", "2027-06-01T00:00:00Z"),
        "gw/new": ("active", None, None),
        "local/static": ("active", None, None),
    }


def test_anthropic_json_translation_reports_uncached_input_tokens(
    client: TestClient, fake: FakeUpstream
) -> None:
    """Chat's prompt_tokens includes the cache; Anthropic's input_tokens does not."""
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 3},
    }
    fake.add_json("abc", "POST", "/chat/completions", 200, {**_CHAT_COMPLETION, "usage": usage})
    r = client.post(
        "/v1/messages",
        json={
            "model": "abc/m1",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert r.json()["usage"] == {
        "input_tokens": 2,
        "output_tokens": 2,
        "cache_read_input_tokens": 5,
        "cache_creation_input_tokens": 3,
    }


def test_chat_stream_from_anthropic_reports_prompt_tokens_from_message_start(
    client: TestClient, fake: FakeUpstream
) -> None:
    """The documented Anthropic stream sends input_tokens only in message_start."""
    fake.add_sse("anth", "/messages", "text")
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "anth/claude",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        },
    ) as r:
        body = b"".join(r.iter_bytes())

    chunks = [
        json.loads(line[6:]) for line in body.decode().split("\n") if line.startswith("data: {")
    ]
    usage = next(c["usage"] for c in reversed(chunks) if c.get("usage"))
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (25, 15)


_HEADER_CONFIG: dict[str, Any] = {
    "providers": {
        "anth": {"format": "anthropic", "base_url": "https://anth.test/v1", "api_key": "sk-anth"},
        "chat": {
            "format": "openai_chat",
            "base_url": "https://chat.test/v1",
            "api_key": "sk-chat",
        },
        "custom": {
            "format": "openai_chat",
            "base_url": "https://custom.test/v1",
            "api_key": "sk-custom",
            "forward_headers": ["X-Custom", "x-team-*"],
            "extra_headers": {"X-Team-Id": "configured"},
        },
    }
}
_ANTHROPIC_MESSAGE: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude",
    "content": [{"type": "text", "text": "hi"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_INBOUND = {
    "anthropic-beta": "beta-1",
    "anthropic-workspace-id": "ws-1",
    "x-claude-code-session-id": "sess-1",
    "x-custom": "custom-1",
    "x-team-a": "team-a",
    "x-team-id": "inbound",
    "authorization": "Bearer sk-proxy-client",
    "cookie": "session=1",
}
_WATCHED = (*_INBOUND, "anthropic-version", "x-api-key")


def _sent_headers(
    path: str, model: str, headers: dict[str, str] | list[tuple[str, str]]
) -> dict[str, str]:
    provider = model.split("/", 1)[0]
    fake = FakeUpstream()
    upstream_path, reply = (
        ("/messages", _ANTHROPIC_MESSAGE)
        if provider == "anth"
        else ("/chat/completions", _CHAT_COMPLETION)
    )
    fake.add_json(provider, "POST", upstream_path, 200, reply)
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with build_client(_HEADER_CONFIG, fake) as client:
        assert client.post(path, json=body, headers=headers).status_code == 200
    sent = fake.requests[-1].headers
    return {name: sent[name] for name in _WATCHED if name in sent}


def test_anthropic_provider_receives_anthropic_headers_only() -> None:
    assert _sent_headers("/v1/messages", "anth/claude", _INBOUND) == {
        "anthropic-beta": "beta-1",
        "anthropic-workspace-id": "ws-1",
        "anthropic-version": "2023-06-01",
        "x-api-key": "sk-anth",
    }


def test_streaming_requests_forward_the_same_headers() -> None:
    fake = FakeUpstream()
    fake.add_sse("anth", "/messages", "text")
    body: dict[str, Any] = {
        "model": "anth/claude",
        "max_tokens": 8,
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    headers = {**_INBOUND, "accept-encoding": "gzip"}
    with (
        build_client(_HEADER_CONFIG, fake) as client,
        client.stream("POST", "/v1/messages", json=body, headers=headers) as r,
    ):
        r.read()
    sent = fake.requests[-1].headers
    assert {name: sent[name] for name in _WATCHED if name in sent} == {
        "anthropic-beta": "beta-1",
        "anthropic-workspace-id": "ws-1",
        "anthropic-version": "2023-06-01",
        "x-api-key": "sk-anth",
    }
    assert sent["accept-encoding"] == "identity"


def test_repeated_header_lines_are_forwarded_as_one_combined_value() -> None:
    # RFC 9110 §5.3: field lines of one name combine, in order, joined by ", ".
    lines = [("anthropic-beta", "beta-1"), ("anthropic-beta", "beta-2,beta-3")]
    sent = _sent_headers("/v1/messages", "anth/claude", lines)
    assert sent["anthropic-beta"] == "beta-1, beta-2,beta-3"


def test_forwarded_anthropic_version_replaces_the_default() -> None:
    sent = _sent_headers("/v1/messages", "anth/claude", {"anthropic-version": "2099-01-01"})
    assert sent["anthropic-version"] == "2099-01-01"


def test_openai_provider_receives_no_inbound_headers_by_default() -> None:
    assert _sent_headers("/v1/chat/completions", "chat/m", _INBOUND) == {
        "authorization": "Bearer sk-chat"
    }


def test_configured_patterns_forward_but_never_credentials_or_configured_headers() -> None:
    assert _sent_headers("/v1/chat/completions", "custom/m", _INBOUND) == {
        "x-custom": "custom-1",
        "x-team-a": "team-a",
        "x-team-id": "configured",
        "authorization": "Bearer sk-custom",
    }


_PARAMS_CONFIG: dict[str, Any] = {
    "providers": {
        "gw": {
            "format": "openai_chat",
            "base_url": "https://gw.test/v1",
            "request_defaults": {"seed": 1, "shared": "provider-default"},
            "request_overrides": {"temperature": 0.1, "provider_forced": True},
            "drop_params": ["top_p"],
        }
    },
    "models": {
        "gw/tuned": {
            "request_defaults": {"shared": "model-default", "model_default": "m"},
            "request_overrides": {"temperature": 0.2},
            "drop_params": ["user"],
        }
    },
}
_CLIENT_PARAMS = {"shared": "client", "temperature": 0.9, "top_p": 0.5, "user": "u-1"}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "gw/tuned",
            {
                "seed": 1,
                "model_default": "m",
                "shared": "client",
                "temperature": 0.2,
                "provider_forced": True,
            },
        ),
        (
            "gw/plain",
            {
                "seed": 1,
                "shared": "client",
                "temperature": 0.1,
                "provider_forced": True,
                "user": "u-1",
            },
        ),
    ],
)
def test_passthrough_body_merges_defaults_request_overrides_then_drops(
    model: str, expected: dict[str, Any]
) -> None:
    fake = FakeUpstream()
    fake.add_json("gw", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    messages = [{"role": "user", "content": "hi"}]
    with build_client(_PARAMS_CONFIG, fake) as client:
        body = {"model": model, "messages": messages, **_CLIENT_PARAMS}
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    sent = fake.requests[-1].json()
    assert sent == {"model": model.split("/", 1)[1], "messages": messages, **expected}


@pytest.mark.parametrize("stream", [False, True])
def test_translated_body_gets_configured_params(stream: bool) -> None:
    fake = FakeUpstream()
    if stream:
        fake.add_sse("gw", "/chat/completions", "text")
    else:
        fake.add_json("gw", "POST", "/chat/completions", 200, _CHAT_COMPLETION)
    body = {
        "model": "gw/tuned",
        "max_tokens": 8,
        "temperature": 0.9,
        "top_p": 0.5,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with build_client(_PARAMS_CONFIG, fake) as client:
        assert client.post("/v1/messages", json=body).status_code == 200
    sent = fake.requests[-1].json()
    assert {
        k: sent.get(k) for k in ("seed", "model_default", "temperature", "provider_forced")
    } == {
        "seed": 1,
        "model_default": "m",
        "temperature": 0.2,
        "provider_forced": True,
    }
    assert "top_p" not in sent
    assert sent.get("stream", False) is stream


@pytest.mark.parametrize(
    ("client_max", "default_max", "model_max", "sent_max"),
    [
        (None, None, None, 4096),
        (None, 32000, None, 32000),
        (None, None, 64000, 64000),
        (None, 32000, 64000, 32000),
        (100, 32000, 64000, 100),
        (64001, None, 64000, 64000),
    ],
)
def test_anthropic_max_tokens_is_the_clients_else_the_default_else_the_models_else_4096(
    client_max: int | None, default_max: int | None, model_max: int | None, sent_max: int
) -> None:
    provider: dict[str, Any] = {"format": "anthropic", "base_url": "https://anth.test/v1"}
    if default_max is not None:
        provider["request_defaults"] = {"max_tokens": default_max}
    fake = FakeUpstream()
    fake.add_json("anth", "POST", "/messages", 200, _ANTHROPIC_MESSAGE)
    body: dict[str, Any] = {
        "model": "anth/claude",
        "messages": [{"role": "user", "content": "hi"}],
    }
    if client_max is not None:
        body["max_tokens"] = client_max
    config: dict[str, Any] = {"providers": {"anth": provider}}
    if model_max is not None:
        config["models"] = {"anth/claude": {"max_output_tokens": model_max}}
    with build_client(config, fake) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert fake.requests[-1].json()["max_tokens"] == sent_max


def test_model_capabilities_shape_the_translated_request() -> None:
    fake = FakeUpstream()
    fake.add_json("anth", "POST", "/messages", 200, _ANTHROPIC_MESSAGE)
    config: dict[str, Any] = {
        "providers": {"anth": {"format": "anthropic", "base_url": "https://anth.test/v1"}},
        "models": {
            "anth/claude-haiku-4-5": {
                "supports": {
                    "adaptive_thinking": False,
                    "mid_conversation_system": False,
                    "sampling_params": ["top_k"],
                },
            }
        },
    }
    body = {
        "model": "anth/claude-haiku-4-5",
        "max_tokens": 8000,
        "temperature": 0.5,
        "reasoning_effort": "low",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "be brief"},
        ],
    }
    with build_client(config, fake) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert fake.requests[-1].json() == {
        "model": "claude-haiku-4-5",
        "max_tokens": 8000,
        "system": [{"type": "text", "text": "be brief"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "cache_control": {"type": "ephemeral"},
    }


def test_count_tokens_ignores_configured_params() -> None:
    fake = FakeUpstream()
    with build_client(_PARAMS_CONFIG, fake) as client:
        body = {"model": "gw/tuned", "messages": [{"role": "user", "content": "hi"}]}
        assert client.post("/v1/messages/count_tokens", json=body).status_code == 200
    assert fake.requests == []
