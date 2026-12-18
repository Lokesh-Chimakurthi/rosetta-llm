"""Token usage across formats (`rosetta.usage`): one meaning of input tokens everywhere.

Anthropic's input_tokens excludes cache reads and writes; OpenAI's prompt and
input tokens include them. Numbers below are worked by hand from that rule.
"""

from __future__ import annotations

from typing import Any

import orjson
import pytest

from rosetta.ir.response import Usage
from rosetta.usage import (
    from_anthropic,
    from_chat,
    from_responses,
    to_anthropic,
    to_chat,
    to_responses,
)
from tests.support.contracts import parse_sse
from tests.support.upstream import FakeUpstream, build_client


def test_anthropic_input_tokens_gain_the_cache_counts() -> None:
    assert from_anthropic(
        {
            "input_tokens": 10,
            "cache_read_input_tokens": 90,
            "cache_creation_input_tokens": 5,
            "output_tokens": 7,
            "output_tokens_details": {"thinking_tokens": 4},
        }
    ) == Usage(
        input_tokens=105,
        output_tokens=7,
        cache_read_input_tokens=90,
        cache_creation_input_tokens=5,
        reasoning_tokens=4,
    )


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            Usage(input_tokens=100, output_tokens=3, cache_read_input_tokens=90),
            {
                "input_tokens": 10,
                "output_tokens": 3,
                "cache_read_input_tokens": 90,
                "cache_creation_input_tokens": 0,
            },
        ),
        # Counts that do not add up never go negative.
        (
            Usage(input_tokens=5, cache_read_input_tokens=90, reasoning_tokens=2),
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 90,
                "cache_creation_input_tokens": 0,
                "output_tokens_details": {"thinking_tokens": 2},
            },
        ),
    ],
)
def test_to_anthropic(usage: Usage, expected: dict[str, Any]) -> None:
    assert to_anthropic(usage) == expected


def test_openai_renderings_always_carry_cache_and_reasoning_details() -> None:
    usage = Usage(
        input_tokens=100, output_tokens=8, cache_read_input_tokens=90, reasoning_tokens=3
    )
    assert to_chat(usage) == {
        "prompt_tokens": 100,
        "completion_tokens": 8,
        "total_tokens": 108,
        "prompt_tokens_details": {"cached_tokens": 90, "cache_write_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    assert to_responses(Usage()) == {
        "input_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 0,
    }


def test_from_openai_sets_only_the_reported_fields() -> None:
    # A stream's usage is merged per field, so an unreported count must stay unset.
    assert from_chat({"completion_tokens": 4}).model_fields_set == {"output_tokens"}
    assert from_responses(
        {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 2}}
    ).model_fields_set == {"input_tokens", "cache_read_input_tokens"}


_CONFIG: dict[str, Any] = {
    "providers": {
        "anth": {"format": "anthropic", "base_url": "https://anth.test/v1", "api_key": "k"},
        "chat": {"format": "openai_chat", "base_url": "https://chat.test/v1", "api_key": "k"},
    }
}
_HI = [{"role": "user", "content": "hi"}]
_ANTHROPIC_USAGE = {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 3}
_CHAT_USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 3,
    "total_tokens": 103,
    "prompt_tokens_details": {"cached_tokens": 90},
}


def _anthropic_upstream(stream: bool) -> FakeUpstream:
    fake = FakeUpstream()
    if not stream:
        fake.add_json(
            "anth",
            "POST",
            "/messages",
            200,
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": _ANTHROPIC_USAGE,
            },
        )
        return fake
    start: dict[str, Any] = {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 1},
        },
    }
    delta = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 3},
    }
    events = [
        ("message_start", start),
        ("message_delta", delta),
        ("message_stop", {"type": "message_stop"}),
    ]
    fake.add_sse(
        "anth",
        "/messages",
        b"".join(f"event: {n}\ndata: ".encode() + orjson.dumps(d) + b"\n\n" for n, d in events),
    )
    return fake


def _chat_upstream(stream: bool) -> FakeUpstream:
    fake = FakeUpstream()
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": "hi"},
        "finish_reason": "stop",
    }
    if not stream:
        fake.add_json(
            "chat",
            "POST",
            "/chat/completions",
            200,
            {
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [choice],
                "usage": _CHAT_USAGE,
            },
        )
        return fake
    chunks: list[dict[str, Any]] = [
        {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
        },
        {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [],
            "usage": _CHAT_USAGE,
        },
    ]
    body = b"".join(b"data: " + orjson.dumps(c) + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
    fake.add_sse("chat", "/chat/completions", body)
    return fake


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_anthropic_cache_reads_count_in_chat_prompt_tokens(stream: bool) -> None:
    body: dict[str, Any] = {"model": "anth/m", "stream": stream, "messages": _HI}
    if stream:
        body["stream_options"] = {"include_usage": True}
    with build_client(_CONFIG, _anthropic_upstream(stream)) as client:
        r = client.post("/v1/chat/completions", json=body)
    if stream:
        [usage] = [
            c["usage"]
            for ev in parse_sse(r.content)
            if ev.data != "[DONE]" and (c := orjson.loads(ev.data)).get("usage")
        ]
    else:
        usage = r.json()["usage"]
    assert (usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]) == (100, 90)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_chat_cached_tokens_leave_anthropic_input_tokens(stream: bool) -> None:
    body = {"model": "chat/m", "max_tokens": 8, "stream": stream, "messages": _HI}
    with build_client(_CONFIG, _chat_upstream(stream)) as client:
        r = client.post("/v1/messages", json=body)
    if stream:
        [usage] = [
            orjson.loads(ev.data)["usage"]
            for ev in parse_sse(r.content)
            if ev.event == "message_delta"
        ]
    else:
        usage = r.json()["usage"]
    assert (usage["input_tokens"], usage["cache_read_input_tokens"]) == (10, 90)
