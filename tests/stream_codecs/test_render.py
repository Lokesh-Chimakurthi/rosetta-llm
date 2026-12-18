"""Renderers own outbound indices and ids, whatever IR indices arrive."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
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
    async def source() -> AsyncIterator[CanonicalStreamEvent]:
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
