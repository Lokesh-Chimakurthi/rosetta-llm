"""Renderers own outbound indices and ids, whatever IR indices arrive."""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from rosetta.ir.events import (
    CanonicalStreamEvent,
    MessageDeltaEvent,
    MessageStartEvent,
    MessageStopEvent,
    PartDeltaEvent,
    PartStartEvent,
    PartStopEvent,
)
from rosetta.ir.response import StopInfo
from rosetta.sse import OutboundEvent
from rosetta.stop_reasons import StopReason
from rosetta.stream_codecs import RenderOptions
from rosetta.stream_codecs import anthropic as ac_stream
from rosetta.stream_codecs import openai_chat as oc_stream
from rosetta.stream_codecs import openai_responses as or_stream

_OPTIONS = RenderOptions(include_usage=False, requested_model="client/model")


def _two_tools_after_reasoning(start: MessageStartEvent) -> list[CanonicalStreamEvent]:
    # IR indices are sparse and out of order, as any parser may number its parts.
    return [
        start,
        PartStartEvent(index=4, part_type="reasoning"),
        PartDeltaEvent(index=4, delta_type="reasoning", text="plan"),
        PartStopEvent(index=4),
        PartStartEvent(index=9, part_type="tool_call", call_id="call_a", name="a"),
        PartDeltaEvent(index=9, delta_type="json", text="{}"),
        PartStartEvent(index=2, part_type="tool_call", call_id="call_b", name="b"),
        PartDeltaEvent(index=2, delta_type="json", text="{}"),
        PartStopEvent(index=9),
        PartStopEvent(index=2),
        MessageDeltaEvent(stop=StopInfo(reason=StopReason("tool_use"), raw="tool_use")),
        MessageStopEvent(),
    ]


async def _collect(
    render: Any, events: list[CanonicalStreamEvent], options: RenderOptions = _OPTIONS
) -> list[OutboundEvent]:
    async def source() -> AsyncGenerator[CanonicalStreamEvent]:
        for event in events:
            yield event

    return [e async for e in render(source(), options)]


def _payloads(events: list[OutboundEvent]) -> list[dict[str, Any]]:
    return [e.data for e in events if isinstance(e.data, dict)]


async def test_chat_tool_call_indices_count_tool_parts_from_zero() -> None:
    out = _payloads(
        await _collect(oc_stream.render_events, _two_tools_after_reasoning(MessageStartEvent()))
    )
    calls = [
        (tc["index"], tc.get("id"))
        for chunk in out
        for choice in chunk["choices"]
        for tc in choice["delta"].get("tool_calls") or []
    ]
    assert calls == [(0, "call_a"), (0, None), (1, "call_b"), (1, None)]
    assert {chunk["model"] for chunk in out} == {"client/model"}


async def test_responses_items_get_dense_output_indices_and_fresh_ids() -> None:
    out = _payloads(
        await _collect(or_stream.render_events, _two_tools_after_reasoning(MessageStartEvent()))
    )
    added = [e for e in out if e["type"] == "response.output_item.added"]
    assert [(e["output_index"], e["item"]["type"]) for e in added] == [
        (0, "reasoning"),
        (1, "function_call"),
        (2, "function_call"),
    ]
    ids = [e["item"]["id"] for e in added]
    assert [i.split("_")[0] for i in ids] == ["rs", "fc", "fc"]
    assert all(re.fullmatch(r"(rs|fc)_[0-9a-f]{32}", i) for i in ids)
    assert len(set(ids)) == 3
    deltas = [e["output_index"] for e in out if e["type"].endswith(".delta")]
    assert deltas == [0, 1, 2]
    assert re.fullmatch(r"resp_[0-9a-f]{32}", out[0]["response"]["id"])


async def test_responses_id_is_the_upstream_id_when_the_start_carries_one() -> None:
    out = _payloads(
        await _collect(
            or_stream.render_events, _two_tools_after_reasoning(MessageStartEvent(id="resp_up"))
        )
    )
    assert {e["response"]["id"] for e in out if "response" in e} == {"resp_up"}


@pytest.mark.parametrize(
    ("reason", "terminal", "details"),
    [
        (StopReason.TOOL_USE, "response.completed", None),
        (StopReason.END_TURN, "response.completed", None),
        (StopReason.MAX_TOKENS, "response.incomplete", {"reason": "max_output_tokens"}),
    ],
)
async def test_responses_terminal_follows_the_stop_reason(
    reason: StopReason, terminal: str, details: dict[str, str] | None
) -> None:
    events: list[CanonicalStreamEvent] = [
        MessageStartEvent(),
        MessageDeltaEvent(stop=StopInfo(reason=reason, raw=reason.value)),
        MessageStopEvent(),
    ]
    [end] = [
        e for e in _payloads(await _collect(or_stream.render_events, events)) if "response" in e
    ][1:]
    assert end["type"] == terminal
    assert end["response"]["status"] == terminal.removeprefix("response.")
    assert end["response"].get("incomplete_details") == details


def _reasoning_with_signature(
    signature: str, *, early: bool, redacted: bool = False
) -> list[CanonicalStreamEvent]:
    sig = PartDeltaEvent(index=0, delta_type="signature", text=signature)
    think = PartDeltaEvent(index=0, delta_type="reasoning", text="hmm")
    return [
        MessageStartEvent(),
        PartStartEvent(index=0, part_type="reasoning", redacted=redacted),
        *([sig, think] if early else [think, sig]),
        PartStopEvent(index=0),
        MessageDeltaEvent(stop=StopInfo(reason=StopReason.END_TURN, raw="stop")),
        MessageStopEvent(),
    ]


async def test_anthropic_signature_is_the_last_delta_before_its_block_stops() -> None:
    out = _payloads(
        await _collect(ac_stream.render_events, _reasoning_with_signature("sig-1", early=True))
    )
    block = [e for e in out if e["type"].startswith("content_block")]
    assert [(e["type"], e.get("delta", {}).get("type")) for e in block] == [
        ("content_block_start", None),
        ("content_block_delta", "thinking_delta"),
        ("content_block_delta", "signature_delta"),
        ("content_block_stop", None),
    ]
    assert block[2]["delta"]["signature"] == "sig-1"


@pytest.mark.parametrize(
    ("signature", "redacted", "encrypted", "item_id"),
    [
        ("gAAAenc@rs_upstream", False, "gAAAenc", "rs_upstream"),
        ("ErUBCkYIBRgC", False, "an1#t:ErUBCkYIBRgC", None),
        ("EmwKAhgBEgy3", True, "an1#r:EmwKAhgBEgy3", None),
    ],
    ids=["responses-carrier", "anthropic-thinking", "anthropic-redacted"],
)
async def test_responses_reasoning_item_done_carries_the_signature(
    signature: str, redacted: bool, encrypted: str, item_id: str | None
) -> None:
    events = _reasoning_with_signature(signature, early=False, redacted=redacted)
    out = _payloads(await _collect(or_stream.render_events, events))
    added = next(e for e in out if e["type"] == "response.output_item.added")
    done = next(e for e in out if e["type"] == "response.output_item.done")
    assert done["item"] == {
        "type": "reasoning",
        "id": item_id or added["item"]["id"],
        "summary": [{"type": "summary_text", "text": "hmm"}],
        "encrypted_content": encrypted,
    }


async def test_anthropic_refusal_part_is_text_with_stop_refusal() -> None:
    events: list[CanonicalStreamEvent] = [
        MessageStartEvent(),
        PartStartEvent(index=0, part_type="refusal"),
        PartDeltaEvent(index=0, delta_type="refusal", text="No."),
        PartStopEvent(index=0),
        MessageDeltaEvent(stop=StopInfo(reason=StopReason.END_TURN, raw="completed")),
        MessageStopEvent(),
    ]
    out = _payloads(await _collect(ac_stream.render_events, events))
    assert [e["content_block"] for e in out if e["type"] == "content_block_start"] == [
        {"type": "text", "text": ""}
    ]
    assert [e["delta"] for e in out if e["type"] == "content_block_delta"] == [
        {"type": "text_delta", "text": "No."}
    ]
    assert (
        next(e for e in out if e["type"] == "message_delta")["delta"]["stop_reason"] == "refusal"
    )
