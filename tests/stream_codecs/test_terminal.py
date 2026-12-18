"""The stream contract `ensure_terminal` enforces between parse and render."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from rosetta.ir.events import (
    CanonicalStreamEvent,
    ErrorEvent,
    MessageDeltaEvent,
    MessageStartEvent,
    MessageStopEvent,
    PartDeltaEvent,
    PartStartEvent,
    PartStopEvent,
    PingEvent,
)
from rosetta.ir.response import Usage
from rosetta.observability import sub_request_log
from rosetta.stop_reasons import StopInfo, StopReason
from rosetta.stream_codecs.terminal import ensure_terminal

_END = StopInfo(reason=StopReason("end_turn"), raw="end_turn")
_TOOL = StopInfo(reason=StopReason("tool_use"), raw="tool_use")
_INCOMPLETE = ErrorEvent(status=502, message="upstream stream ended before completion")


async def _run(*events: CanonicalStreamEvent) -> list[CanonicalStreamEvent]:
    async def source() -> AsyncGenerator[CanonicalStreamEvent]:
        for event in events:
            yield event

    return [e async for e in ensure_terminal(source(), requested_model="client/model")]


async def test_a_well_formed_stream_passes_unchanged() -> None:
    events = [
        MessageStartEvent(model="up"),
        PartStartEvent(index=0, part_type="text"),
        PartDeltaEvent(index=0, text="hi"),
        PartStopEvent(index=0),
        MessageDeltaEvent(stop=_END, usage=Usage(input_tokens=3, output_tokens=1)),
        MessageStopEvent(),
    ]
    assert await _run(*events) == events


async def test_a_start_is_synthesized_and_a_late_upstream_start_dropped() -> None:
    out = await _run(
        PingEvent(),
        PartStartEvent(index=0, part_type="text"),
        MessageStartEvent(model="late"),
        PartStopEvent(index=0),
        MessageDeltaEvent(stop=_END),
        MessageStopEvent(),
    )
    assert out == [
        MessageStartEvent(model="client/model"),
        PartStartEvent(index=0, part_type="text"),
        PartStopEvent(index=0),
        MessageDeltaEvent(stop=_END),
        MessageStopEvent(),
    ]


async def test_an_upstream_start_without_a_model_names_the_requested_one() -> None:
    out = await _run(
        MessageStartEvent(id="msg_1"), MessageDeltaEvent(stop=_END), MessageStopEvent()
    )
    assert out[0] == MessageStartEvent(id="msg_1", model="client/model")


async def test_only_events_that_break_a_rule_count_as_dropped() -> None:
    with sub_request_log("m") as rec:
        await _run(
            PingEvent(),
            MessageStartEvent(model="up"),
            PartDeltaEvent(index=3, text="never started"),
            MessageDeltaEvent(stop=_END),
            MessageStopEvent(),
        )
    assert rec.dropped_events == 1


async def test_reused_unstarted_and_stopped_parts_are_dropped() -> None:
    out = await _run(
        MessageStartEvent(model="up"),
        PartStartEvent(index=0, part_type="reasoning"),
        PartStopEvent(index=0),
        PartStartEvent(index=0, part_type="text"),
        PartDeltaEvent(index=0, text="late delta"),
        PartStopEvent(index=0),
        PartDeltaEvent(index=7, text="never started"),
        PartStartEvent(index=1, part_type="text"),
        PartDeltaEvent(index=1, text="ok"),
        MessageDeltaEvent(stop=_END),
        MessageStopEvent(),
    )
    assert out == [
        MessageStartEvent(model="up"),
        PartStartEvent(index=0, part_type="reasoning"),
        PartStopEvent(index=0),
        PartStartEvent(index=1, part_type="text"),
        PartDeltaEvent(index=1, text="ok"),
        PartStopEvent(index=1),
        MessageDeltaEvent(stop=_END),
        MessageStopEvent(),
    ]


async def test_open_parts_stop_in_start_order_before_the_delta() -> None:
    out = await _run(
        MessageStartEvent(model="up"),
        PartStartEvent(index=2, part_type="tool_call", call_id="a", name="f"),
        PartStartEvent(index=1, part_type="tool_call", call_id="b", name="g"),
        MessageDeltaEvent(stop=_TOOL),
        MessageStopEvent(),
    )
    assert out[3:] == [
        PartStopEvent(index=2),
        PartStopEvent(index=1),
        MessageDeltaEvent(stop=_TOOL),
        MessageStopEvent(),
    ]


async def test_deltas_merge_first_stop_and_last_usage_per_field() -> None:
    out = await _run(
        MessageStartEvent(model="up"),
        MessageDeltaEvent(usage=Usage(input_tokens=10, output_tokens=1)),
        MessageDeltaEvent(stop=_TOOL),
        MessageDeltaEvent(stop=None, usage=Usage(output_tokens=7)),
        MessageDeltaEvent(stop=_END, usage=Usage(cache_read_input_tokens=4)),
        MessageStopEvent(),
    )
    assert out == [
        MessageStartEvent(model="up"),
        MessageDeltaEvent(
            stop=_TOOL,
            usage=Usage(input_tokens=10, output_tokens=7, cache_read_input_tokens=4),
        ),
        MessageStopEvent(),
    ]


async def test_input_ending_after_stop_information_still_terminates() -> None:
    out = await _run(
        MessageStartEvent(model="up"),
        PartStartEvent(index=0, part_type="text"),
        MessageDeltaEvent(stop=_END, usage=Usage(output_tokens=2)),
    )
    assert out[-3:] == [
        PartStopEvent(index=0),
        MessageDeltaEvent(stop=_END, usage=Usage(output_tokens=2)),
        MessageStopEvent(),
    ]


async def test_nothing_follows_the_message_stop() -> None:
    out = await _run(
        MessageStartEvent(model="up"),
        MessageDeltaEvent(stop=_END),
        MessageStopEvent(),
        PartStartEvent(index=0, part_type="text"),
        MessageStopEvent(),
    )
    assert out == [MessageStartEvent(model="up"), MessageDeltaEvent(stop=_END), MessageStopEvent()]


async def test_an_end_without_stop_information_is_an_error_not_end_turn() -> None:
    assert await _run(
        MessageStartEvent(model="up"),
        PartStartEvent(index=0, part_type="text"),
        PartDeltaEvent(index=0, text="Hel"),
        MessageDeltaEvent(usage=Usage(output_tokens=1)),
        MessageStopEvent(),
    ) == [
        MessageStartEvent(model="up"),
        PartStartEvent(index=0, part_type="text"),
        PartDeltaEvent(index=0, text="Hel"),
        _INCOMPLETE,
    ]
    assert await _run() == [MessageStartEvent(model="client/model"), _INCOMPLETE]


async def test_an_error_is_the_last_event() -> None:
    error = ErrorEvent(status=529, message="Overloaded")
    out = await _run(
        PartStartEvent(index=0, part_type="text"),
        error,
        MessageDeltaEvent(stop=_END),
        MessageStopEvent(),
    )
    assert out == [
        MessageStartEvent(model="client/model"),
        PartStartEvent(index=0, part_type="text"),
        error,
    ]
