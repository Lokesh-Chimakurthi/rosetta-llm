"""Reasoning comes back to the vendor that made it, unchanged, and to no other.

Anthropic reasoning through a Responses client is in `test_roundtrip.py`.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import pytest

from rosetta.codecs import anthropic as ac
from rosetta.codecs import openai_chat as oc
from rosetta.codecs import openai_responses as orc
from rosetta.config import Format
from rosetta.stream_codecs import RenderOptions
from rosetta.stream_codecs import anthropic as ac_stream
from rosetta.stream_codecs import openai_responses as or_stream
from rosetta.stream_codecs.terminal import ensure_terminal
from tests.support.render import translate
from tests.support.upstream import load_fixture

_REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [{"type": "summary_text", "text": "Plan."}],
    # An `@` inside: only the last one separates the id.
    "encrypted_content": "gAAA@bbb==",
}
_SILENT: dict[str, Any] = {
    "type": "reasoning",
    "id": "rs_2",
    "summary": [],
    "encrypted_content": "gCCC",
}
_COMPACTION = {"type": "compaction", "id": "cmp_1", "encrypted_content": "gDDD"}


def _next_turn(content: list[dict[str, Any]]) -> dict[str, Any]:
    """An Anthropic client's next request, `content` being the reply it got."""
    return {
        "max_tokens": 16,
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": content},
            {"role": "user", "content": "next"},
        ],
    }


def _reasoning_items(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in body["input"] if i["type"] in ("reasoning", "compaction")]


def test_responses_reasoning_survives_an_anthropic_client_turn() -> None:
    items = [_REASONING, _SILENT, _COMPACTION]
    reply = ac.render_response(orc.parse_response({"status": "completed", "output": items}))
    assert [b["type"] for b in reply["content"]] == ["thinking"] * 3
    body, _ = translate("anthropic", "openai_responses", _next_turn(reply["content"]))
    assert _reasoning_items(body) == items


async def test_streamed_responses_reasoning_survives_an_anthropic_client_turn() -> None:
    async def upstream() -> AsyncGenerator[bytes]:
        yield load_fixture("openai_responses", "reasoning_encrypted_tool")

    block: dict[str, Any] = {"type": "thinking", "thinking": "", "signature": ""}
    events = ac_stream.render_events(
        ensure_terminal(or_stream.parse(upstream()), requested_model="m"),
        RenderOptions(include_usage=False),
    )
    async for event in events:
        delta = event.data.get("delta") if isinstance(event.data, dict) else None
        for key in ("thinking", "signature"):
            block[key] += (delta or {}).get(key, "")
    body, _ = translate("anthropic", "openai_responses", _next_turn([block]))
    # The item of reasoning_encrypted_tool.sse, as its output_item.done states it.
    assert _reasoning_items(body) == [
        {
            "type": "reasoning",
            "id": "rs_enc_01",
            "summary": [{"type": "summary_text", "text": "Need the weather tool."}],
            "encrypted_content": "gAAAAABoENCRYPTEDREASONING01",
        }
    ]


@pytest.mark.parametrize(
    ("signature", "item"),
    [
        ("gAAA@bbb==@rs_1", _REASONING),
        ("cm1#gDDD@cmp_1", _COMPACTION),
    ],
    ids=["untagged", "compaction"],
)
def test_signatures_issued_before_the_tag_still_decode(
    signature: str, item: dict[str, Any]
) -> None:
    text = "Plan." if item["type"] == "reasoning" else ""
    block = {"type": "thinking", "thinking": text, "signature": signature}
    body, _ = translate("anthropic", "openai_responses", _next_turn([block]))
    assert _reasoning_items(body) == [item]


_THINKING = {"type": "thinking", "thinking": "Hm.", "signature": "EqoBCkgIARABGAIiQL2Sig"}


@pytest.mark.parametrize(
    ("source", "to", "body"),
    [
        pytest.param("anthropic", "openai_responses", _next_turn([_THINKING]), id="anthropic"),
        # What a Chat provider's reasoning looks like to an Anthropic client: unsigned.
        pytest.param(
            "anthropic",
            "openai_responses",
            _next_turn([{**_THINKING, "signature": ""}]),
            id="unsigned",
        ),
        pytest.param(
            "openai_responses",
            "anthropic",
            {"input": [{"role": "user", "content": "q"}, _REASONING, _COMPACTION]},
            id="responses",
        ),
        *(
            pytest.param(
                "openai_chat",
                to,
                {
                    "messages": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "a", "reasoning_content": "Hm."},
                    ]
                },
                id=f"chat-to-{to}",
            )
            for to in ("anthropic", "openai_responses")
        ),
    ],
)
def test_another_vendors_reasoning_is_left_out(
    source: Format, to: Format, body: dict[str, Any]
) -> None:
    sent, _ = translate(source, to, body)
    text = str(sent)
    assert "thinking" not in text
    assert "reasoning" not in text
    assert "Hm." not in text


@pytest.mark.parametrize("block", [_THINKING, {**_THINKING, "signature": "rs1#gAAA@rs_1"}])
def test_chat_gets_the_text_of_any_reasoning(block: dict[str, Any]) -> None:
    body, _ = translate(
        "anthropic", "openai_chat", _next_turn([block, {"type": "text", "text": "a"}])
    )
    assert body["messages"][1] == {
        "role": "assistant",
        "content": "a",
        "reasoning_content": "Hm.",
    }


def test_a_chat_reply_reaches_the_client_reasoning_first() -> None:
    message = {"role": "assistant", "content": "21", "reasoning_content": "3 x 7"}
    reply = oc.parse_response({"choices": [{"message": message, "finish_reason": "stop"}]})
    assert ac.render_response(reply)["content"] == [
        {"type": "thinking", "thinking": "3 x 7", "signature": ""},
        {"type": "text", "text": "21"},
    ]
    assert [item["type"] for item in orc.render_response(reply)["output"]] == [
        "reasoning",
        "message",
    ]


def test_reasoning_an_open_weight_server_puts_in_content_is_read() -> None:
    item: dict[str, Any] = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": "Raw."}],
    }
    reply = oc.render_response(orc.parse_response({"status": "completed", "output": [item]}))
    assert reply["choices"][0]["message"]["reasoning_content"] == "Raw."
