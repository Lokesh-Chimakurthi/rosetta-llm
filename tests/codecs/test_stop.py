"""Non-stream stop reasons across formats: parse the upstream reply, render for the client."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.codecs.registry import PARSE_RESPONSE, RENDER_RESPONSE
from rosetta.config import Format
from tests.support.upstream import FakeUpstream, build_client

_CALL = {"name": "get_weather", "arguments": '{"location": "Paris"}'}
_RESPONSES_TOOL_CALL: dict[str, Any] = {
    "id": "resp_1",
    "object": "response",
    "model": "gpt-5",
    "status": "completed",
    "output": [{"type": "function_call", "id": "fc_1", "call_id": "call_1", **_CALL}],
    "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
}
# Servers such as vLLM and OpenAI with a forced tool_choice finish a tool call with "stop".
_CHAT_TOOL_CALL_STOP: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": _CALL}],
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
}
_RESPONSES_TRUNCATED: dict[str, Any] = {
    "id": "resp_2",
    "object": "response",
    "model": "gpt-5",
    "status": "incomplete",
    "incomplete_details": {"reason": "max_output_tokens"},
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "incomplete",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "The answer is", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 5, "output_tokens": 16, "total_tokens": 21},
}


def _client_stop(fmt: Format, body: dict[str, Any]) -> Any:
    if fmt == "anthropic":
        return body["stop_reason"]
    if fmt == "openai_chat":
        return body["choices"][0]["finish_reason"]
    return body["status"], (body.get("incomplete_details") or {}).get("reason")


@pytest.mark.parametrize(
    ("upstream", "reply", "client", "expected"),
    [
        ("openai_responses", _RESPONSES_TOOL_CALL, "anthropic", "tool_use"),
        ("openai_responses", _RESPONSES_TOOL_CALL, "openai_chat", "tool_calls"),
        ("openai_chat", _CHAT_TOOL_CALL_STOP, "anthropic", "tool_use"),
        ("openai_chat", _CHAT_TOOL_CALL_STOP, "openai_responses", ("completed", None)),
        ("openai_responses", _RESPONSES_TRUNCATED, "anthropic", "max_tokens"),
        ("openai_responses", _RESPONSES_TRUNCATED, "openai_chat", "length"),
    ],
)
def test_client_sees_the_upstream_stop(
    upstream: Format, reply: dict[str, Any], client: Format, expected: Any
) -> None:
    rendered = RENDER_RESPONSE[client](PARSE_RESPONSE[upstream](reply))
    assert _client_stop(client, rendered) == expected


def test_anthropic_max_tokens_reaches_a_responses_client_as_incomplete() -> None:
    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [{"type": "text", "text": "cut"}],
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    rendered = RENDER_RESPONSE["openai_responses"](PARSE_RESPONSE["anthropic"](reply))
    assert _client_stop("openai_responses", rendered) == ("incomplete", "max_output_tokens")


@pytest.mark.parametrize(
    ("code", "status", "kind"),
    [
        ("server_error", 500, "api_error"),
        ("rate_limit_exceeded", 429, "rate_limit_error"),
        ("invalid_prompt", 400, "invalid_request_error"),
        ("brand_new_code", 502, "api_error"),
    ],
)
def test_a_failed_responses_reply_gets_the_status_of_its_code_and_the_upstream_message(
    code: str, status: int, kind: str
) -> None:
    fake = FakeUpstream()
    failed: dict[str, Any] = {
        **_RESPONSES_TOOL_CALL,
        "status": "failed",
        "output": [],
        "error": {"code": code, "message": "The model failed to generate a response."},
    }
    fake.add_json("resp", "POST", "/responses", 200, failed)
    config = {
        "providers": {
            "resp": {
                "format": "openai_responses",
                "base_url": "https://resp.test/v1",
                "api_key": "k",
            }
        }
    }
    with build_client(config, fake) as client:
        r = client.post(
            "/v1/messages",
            json={
                "model": "resp/m",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert r.status_code == status
    assert r.json()["error"] == {
        "type": kind,
        "message": "The model failed to generate a response.",
    }
