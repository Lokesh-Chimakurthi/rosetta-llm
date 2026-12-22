"""Where system text and tool results end up in another format's conversation."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Capabilities, Format
from tests.support.render import translate

_A: Format = "anthropic"
_C: Format = "openai_chat"
_R: Format = "openai_responses"
_EPHEMERAL = {"type": "ephemeral"}


def _text(text: str, **fields: Any) -> dict[str, Any]:
    return {"type": "text", "text": text, **fields}


def _say(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "content": text}


def _call(call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}


@pytest.mark.parametrize(
    ("source", "body"),
    [
        (
            _C,
            {
                "messages": [
                    _say("system", "one"),
                    {"role": "developer", "content": [_text("two"), _text("three")]},
                    _say("user", "hi"),
                ]
            },
        ),
        (
            _R,
            {
                "instructions": "one",
                "input": [
                    {"type": "message", "role": "system", "content": "two"},
                    {"role": "developer", "content": [{"type": "input_text", "text": "three"}]},
                    {"role": "user", "content": "hi"},
                ],
            },
        ),
    ],
)
def test_opening_system_text_becomes_anthropic_blocks_in_order(
    source: Format, body: dict[str, Any]
) -> None:
    sent, _ = translate(source, _A, body)
    assert sent["system"] == [_text("one"), _text("two"), _text("three")]
    assert sent["messages"] == [{"role": "user", "content": [_text("hi")]}]


def test_anthropic_system_blocks_become_one_text() -> None:
    body = {
        "max_tokens": 16,
        "system": [_text("one"), _text("two")],
        "messages": [_say("user", "hi")],
    }
    chat, _ = translate(_A, _C, body)
    assert chat["messages"] == [_say("system", "one\n\ntwo"), _say("user", "hi")]
    responses, _ = translate(_A, _R, body)
    assert responses["instructions"] == "one\n\ntwo"


_LATE = [
    _say("user", "q1"),
    _say("assistant", "a1"),
    _say("user", "q2"),
    _say("system", "be brief"),
]


def test_a_later_system_message_keeps_its_place() -> None:
    to_responses, _ = translate(_C, _R, {"messages": _LATE})
    assert "instructions" not in to_responses
    assert [m["role"] for m in to_responses["input"]] == ["user", "assistant", "user", "developer"]

    to_anthropic, _ = translate(_C, _A, {"messages": _LATE})
    assert "system" not in to_anthropic
    assert to_anthropic["messages"][-1] == {"role": "system", "content": [_text("be brief")]}

    marked = [
        *_LATE[:3],
        {"role": "system", "content": [_text("be brief", cache_control=_EPHEMERAL)]},
    ]
    to_chat, _ = translate(_A, _C, {"max_tokens": 16, "messages": marked})
    assert to_chat["messages"] == marked


@pytest.mark.parametrize("to", [_A, _R])
def test_a_model_without_later_system_messages_gets_them_at_the_start(to: Format) -> None:
    body, _ = translate(
        _C,
        to,
        {"messages": [_say("system", "first"), *_LATE]},
        supports=Capabilities(mid_conversation_system=False),
    )
    if to == "anthropic":
        assert body["system"] == [_text("first"), _text("be brief")]
        roles = [m["role"] for m in body["messages"]]
    else:
        assert body["instructions"] == "first\n\nbe brief"
        roles = [m["role"] for m in body["input"]]
    assert roles == ["user", "assistant", "user"]


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        pytest.param(
            [_say("user", "q"), _say("system", "s"), _say("assistant", "a"), _say("user", "r")],
            [("user", "q"), ("system", "s"), ("assistant", "a"), ("user", "r")],
            id="already-valid",
        ),
        pytest.param(
            [_say("user", "q"), _say("system", "s"), _say("user", "r")],
            [("user", "q|r"), ("system", "s")],
            id="between-user-messages",
        ),
        pytest.param(
            [
                _say("user", "q"),
                _say("assistant", "a"),
                _say("system", "s"),
                _say("system", "t"),
                _say("user", "r"),
            ],
            [("user", "q"), ("assistant", "a"), ("user", "r"), ("system", "s|t")],
            id="after-assistant",
        ),
        pytest.param(
            [_say("user", "q"), _say("assistant", "a"), _say("system", "s")],
            [("user", "q"), ("assistant", "a"), ("user", "System: s")],
            id="last-after-assistant",
        ),
        pytest.param(
            [
                _say("user", "q"),
                {"role": "assistant", "tool_calls": [_call("c1")]},
                _say("system", "s"),
                {"role": "tool", "tool_call_id": "c1", "content": "r"},
            ],
            [("user", "q"), ("assistant", "c1"), ("user", "c1"), ("system", "s")],
            id="between-call-and-result",
        ),
    ],
)
def test_system_messages_go_where_anthropic_takes_them(
    messages: list[dict[str, Any]], expected: list[tuple[str, str]]
) -> None:
    body, _ = translate(_C, _A, {"messages": messages})
    got = [
        (
            m["role"],
            "|".join(b.get("text") or b.get("id") or b["tool_use_id"] for b in m["content"]),
        )
        for m in body["messages"]
    ]
    assert got == expected


def test_a_responses_turn_with_two_calls_is_one_chat_message() -> None:
    """OpenAI refuses a tool call whose message is not directly followed by its result."""

    def call(call_id: str) -> dict[str, Any]:
        return {"type": "function_call", "call_id": call_id, "name": "f", "arguments": "{}"}

    def output(call_id: str) -> dict[str, Any]:
        return {"type": "function_call_output", "call_id": call_id, "output": call_id}

    body, _ = translate(
        _R,
        _C,
        {
            "input": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
                call("c1"),
                {"role": "developer", "content": "s"},
                call("c2"),
                output("c1"),
                output("c2"),
                {"role": "user", "content": "next"},
            ]
        },
    )
    assert body["messages"] == [
        _say("user", "q"),
        {**_say("assistant", "Checking."), "tool_calls": [_call("c1"), _call("c2")]},
        {"role": "tool", "tool_call_id": "c1", "content": "c1"},
        {"role": "tool", "tool_call_id": "c2", "content": "c2"},
        _say("system", "s"),
        _say("user", "next"),
    ]


def test_a_system_message_waiting_for_a_result_that_never_comes_is_kept() -> None:
    body, _ = translate(
        _C,
        _R,
        {
            "messages": [
                {"role": "assistant", "tool_calls": [_call("c1")]},
                _say("system", "s"),
                _say("user", "stop"),
            ]
        },
    )
    assert [i.get("role", i["type"]) for i in body["input"]] == [
        "function_call",
        "developer",
        "user",
    ]
    chat, _ = translate(
        _R,
        _C,
        {
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"role": "developer", "content": "s"},
                {"role": "user", "content": "stop"},
            ]
        },
    )
    assert [m["role"] for m in chat["messages"]] == ["assistant", "system", "user"]
