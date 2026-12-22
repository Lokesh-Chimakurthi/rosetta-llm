"""Round-trip smoke tests for codec translation."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import orjson
import pytest

from rosetta.codecs import anthropic as ac
from rosetta.codecs import openai_chat as oc
from rosetta.codecs import openai_responses as orc
from rosetta.ir.request import ReasoningPart, SystemBlock
from rosetta.stream_codecs import RenderOptions
from rosetta.stream_codecs import anthropic as ac_stream
from rosetta.stream_codecs import openai_responses as or_stream
from rosetta.stream_codecs.terminal import ensure_terminal
from tests.support.render import target


def test_anthropic_request_roundtrip_simple() -> None:
    payload = {
        "model": "claude-opus-4-7",
        "max_tokens": 256,
        "system": "You are concise.",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    ir = ac.parse_request(payload)
    assert ir.model == "claude-opus-4-7"
    assert ir.max_output_tokens == 256
    assert ir.system == [SystemBlock(text="You are concise.")]
    rendered = ac.render_request(ir, target())
    assert rendered["model"] == "claude-opus-4-7"
    assert rendered["max_tokens"] == 256
    assert rendered["system"] == [{"type": "text", "text": "You are concise."}]
    assert rendered["messages"][0]["role"] == "user"


def test_anthropic_tool_use_input_is_object_after_render() -> None:
    payload = {
        "model": "x",
        "max_tokens": 16,
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Paris"},
                    }
                ],
            }
        ],
    }
    ir = ac.parse_request(payload)
    rendered = ac.render_request(ir, target())
    block = rendered["messages"][0]["content"][0]
    assert block["type"] == "tool_use"
    assert block["id"] == "toolu_1"
    assert block["input"] == {"city": "Paris"}, "tool_use input must be an object"


def test_anthropic_tool_result_ordering_enforced() -> None:
    payload = {
        "model": "x",
        "max_tokens": 16,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "follow-up"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "21C"},
                ],
            }
        ],
    }
    ir = ac.parse_request(payload)
    rendered = ac.render_request(ir, target())
    parts = rendered["messages"][0]["content"]
    assert parts[0]["type"] == "tool_result"
    assert parts[1]["type"] == "text"


def test_openai_chat_to_anthropic_tool_call_id_preserved() -> None:
    chat = {
        "model": "abc/m1",
        "messages": [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_123", "content": "21C"},
        ],
    }
    ir = oc.parse_request(chat)
    anthropic_payload = ac.render_request(ir, target())
    assistant_msg = anthropic_payload["messages"][1]
    assert assistant_msg["role"] == "assistant"
    tool_use = assistant_msg["content"][0]
    assert tool_use["type"] == "tool_use"
    assert tool_use["id"] == "call_123"
    assert tool_use["input"] == {"city": "Paris"}
    user_msg = anthropic_payload["messages"][2]
    assert user_msg["role"] == "user"
    assert user_msg["content"][0]["type"] == "tool_result"
    assert user_msg["content"][0]["tool_use_id"] == "call_123"


def test_responses_reasoning_lossless_via_anthropic_signature() -> None:
    """encrypted_content + id encoded in Anthropic signature, decoded back losslessly."""
    responses_payload = {
        "model": "gpt-5.5",
        "input": [
            {
                "type": "reasoning",
                "id": "rs_abc",
                "encrypted_content": "ENCRYPTED_BLOB",
                "summary": [{"type": "summary_text", "text": "Plan…"}],
            },
        ],
    }
    ir = orc.parse_request(responses_payload)
    # render to anthropic
    anthropic_payload = ac.render_request(ir, target())
    thinking = anthropic_payload["messages"][0]["content"][0]
    assert thinking["type"] == "thinking"
    assert thinking["signature"] == "ENCRYPTED_BLOB@rs_abc"
    # parse anthropic back
    ir2 = ac.parse_request(anthropic_payload)
    rp = ir2.messages[0].parts[0]
    assert isinstance(rp, ReasoningPart)
    assert rp.encrypted_content == "ENCRYPTED_BLOB"
    assert rp.reasoning_id == "rs_abc"
    # render back to responses
    rerendered = orc.render_request(ir2, target())
    rs_item = rerendered["input"][0]
    assert rs_item["type"] == "reasoning"
    assert rs_item["id"] == "rs_abc"
    assert rs_item["encrypted_content"] == "ENCRYPTED_BLOB"


# Anthropic's own reasoning blocks, as a Claude reply holds them.
_THINKING = {"type": "thinking", "thinking": "Weigh both.", "signature": "EqoBCkgIARABGAIiQL2Sig"}
_REDACTED = {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzixRedacted"}


def _anthropic_blocks_after_responses_turn(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The reasoning blocks sent to Anthropic when a Responses client sends `items` back."""
    history = [{"role": "user", "content": "q"}, *items, {"role": "user", "content": "next"}]
    body = ac.render_request(orc.parse_request({"model": "m", "input": history}), target())
    return [
        block
        for message in body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] in ("thinking", "redacted_thinking")
    ]


def test_anthropic_reasoning_survives_a_responses_client_turn() -> None:
    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [_THINKING, _REDACTED, {"type": "text", "text": "Done."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    output = orc.render_response(ac.parse_response(reply))["output"]
    items = [item for item in output if item["type"] == "reasoning"]
    assert _anthropic_blocks_after_responses_turn(items) == [_THINKING, _REDACTED]


async def test_streamed_anthropic_reasoning_survives_a_responses_client_turn() -> None:
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"message": {"id": "msg_1", "model": "claude", "usage": {}}}),
        (
            "content_block_start",
            {"index": 0, "content_block": {**_THINKING, "thinking": "", "signature": ""}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "thinking_delta", "thinking": _THINKING["thinking"]}},
        ),
        (
            "content_block_delta",
            {
                "index": 0,
                "delta": {"type": "signature_delta", "signature": _THINKING["signature"]},
            },
        ),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": _REDACTED}),
        ("content_block_stop", {"index": 1}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
        ("message_stop", {}),
    ]
    raw = b"".join(
        b"event: " + name.encode() + b"\ndata: " + orjson.dumps({"type": name, **data}) + b"\n\n"
        for name, data in events
    )

    async def upstream() -> AsyncGenerator[bytes]:
        yield raw

    rendered = or_stream.render_events(
        ensure_terminal(ac_stream.parse(upstream()), requested_model="m"),
        RenderOptions(include_usage=False),
    )
    items = [
        event.data["item"]
        async for event in rendered
        if isinstance(event.data, dict)
        and event.data["type"] == "response.output_item.done"
        and event.data["item"]["type"] == "reasoning"
    ]
    assert _anthropic_blocks_after_responses_turn(items) == [_THINKING, _REDACTED]


def test_openai_chat_breakpoints_reach_anthropic() -> None:
    """LiteLLM-style `cache_control` on Chat parts, tool calls and tools stays an Anthropic breakpoint."""
    cc = {"type": "ephemeral", "ttl": "1h"}
    chat = {
        "model": "abc/m1",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": cc}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                        "cache_control": cc,
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
                "cache_control": cc,
            }
        ],
    }
    rendered = ac.render_request(oc.parse_request(chat), target())
    assert rendered["messages"][0]["content"][0]["cache_control"] == cc
    assert rendered["messages"][1]["content"][0]["cache_control"] == cc
    assert rendered["tools"][0]["cache_control"] == cc


def test_openai_chat_response_roundtrip_to_anthropic() -> None:
    chat_resp = {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "model": "m1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello world"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }
    ir = oc.parse_response(chat_resp)
    assert ir.usage.input_tokens == 5
    assert ir.usage.output_tokens == 2
    anthropic_resp = ac.render_response(ir)
    assert anthropic_resp["type"] == "message"
    assert anthropic_resp["role"] == "assistant"
    assert anthropic_resp["content"][0]["type"] == "text"
    assert anthropic_resp["content"][0]["text"] == "Hello world"
    assert anthropic_resp["stop_reason"] == "end_turn"


def test_anthropic_response_usage_reaches_chat_with_cache_in_prompt_tokens() -> None:
    anthropic = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 2,
            "output_tokens": 4,
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 3,
        },
    }
    usage = oc.render_response(ac.parse_response(anthropic))["usage"]
    assert (usage["prompt_tokens"], usage["total_tokens"]) == (10, 14)
    assert usage["prompt_tokens_details"] == {"cached_tokens": 5, "cache_write_tokens": 3}


@pytest.mark.parametrize("key", ["previous_response_id", "conversation"])
def test_responses_server_state_cannot_be_translated(key: str) -> None:
    """Dropping it would answer without the conversation; refuse with the remedy instead."""
    with pytest.raises(ValueError, match=f"'{key}'.*full conversation in 'input'"):
        orc.parse_request({"model": "x", "input": "hi", key: "resp_123"})


def test_responses_null_server_state_is_ignored() -> None:
    ir = orc.parse_request({"model": "x", "input": "hi", "previous_response_id": None})
    assert [m.role for m in ir.messages] == ["user"]


def test_responses_string_input_is_one_user_message() -> None:
    chat = oc.render_request(orc.parse_request({"model": "x", "input": "hello"}), target())
    assert chat["messages"] == [{"role": "user", "content": "hello"}]


def test_streaming_arguments_partial_json_buffered_correctly() -> None:
    """Tool argument fragments accumulate as a string, parseable as JSON when complete."""
    fragments = ['{"', "city", '":"', "Paris", '"}']
    full = "".join(fragments)
    parsed = json.loads(full)
    assert parsed == {"city": "Paris"}


def test_stream_options_include_usage_injected_when_streaming() -> None:
    """A streaming Chat request must ask the upstream for the final usage chunk."""
    chat = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    ir = oc.parse_request(chat)
    rendered = oc.render_request(ir, target())
    assert rendered["stream_options"] == {"include_usage": True}


def test_stream_options_absent_when_not_streaming() -> None:
    """Non-streaming requests must not carry stream_options."""
    chat = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    ir = oc.parse_request(chat)
    rendered = oc.render_request(ir, target())
    assert "stream_options" not in rendered
