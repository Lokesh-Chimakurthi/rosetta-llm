"""Properties every stream parser keeps, checked on every upstream fixture."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path

import orjson
import pytest

from rosetta.codecs.registry import PARSE_RESPONSE, STREAM_PARSE
from rosetta.config import Format
from rosetta.ir.events import (
    CanonicalStreamEvent,
    ErrorEvent,
    MessageStartEvent,
    PartDeltaEvent,
    PartStartEvent,
    PartStopEvent,
)
from tests.support.upstream import load_fixture

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "sse"
_ALL = [
    pytest.param(fmt, path.stem, id=f"{fmt}-{path.stem}")
    for fmt in ("anthropic", "openai_chat", "openai_responses")
    for path in sorted((_FIXTURES / fmt).glob("*.sse"))
]


async def _parse(fmt: Format, raw: bytes) -> list[CanonicalStreamEvent]:
    async def chunks() -> AsyncGenerator[bytes]:
        yield raw

    return [e async for e in STREAM_PARSE[fmt](chunks())]


@pytest.mark.parametrize(("fmt", "name"), _ALL)
async def test_every_part_gets_its_own_index(fmt: Format, name: str) -> None:
    starts = [
        e.index
        for e in await _parse(fmt, load_fixture(fmt, name))
        if isinstance(e, PartStartEvent)
    ]
    assert len(starts) == len(set(starts)), starts


@pytest.mark.parametrize(("fmt", "name"), _ALL)
async def test_each_part_stops_once_after_it_starts(fmt: Format, name: str) -> None:
    started: set[int] = set()
    stopped: list[int] = []
    for event in await _parse(fmt, load_fixture(fmt, name)):
        if isinstance(event, PartStartEvent):
            started.add(event.index)
        elif isinstance(event, PartStopEvent):
            assert event.index in started
            stopped.append(event.index)
    assert len(stopped) == len(set(stopped)), stopped


def _sse(*events: dict[str, object]) -> bytes:
    return b"".join(b"data: " + orjson.dumps(e) + b"\n\n" for e in events)


async def test_responses_done_events_carry_text_no_delta_did() -> None:
    raw = _sse(
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message"}},
        {"type": "response.output_text.done", "output_index": 0, "text": "whole text"},
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {"type": "function_call", "call_id": "c1", "name": "f"},
        },
        {"type": "response.function_call_arguments.done", "output_index": 1, "arguments": "{}"},
        {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message"}},
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {"type": "function_call"},
        },
    )
    deltas = [
        (e.delta_type, e.text)
        for e in await _parse("openai_responses", raw)
        if isinstance(e, PartDeltaEvent)
    ]
    assert deltas == [("text", "whole text"), ("json", "{}")]


@pytest.mark.parametrize(
    "kind",
    [
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning.delta",
    ],
)
async def test_responses_reasoning_deltas_of_every_flavour(kind: str) -> None:
    raw = _sse(
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning"}},
        {"type": kind, "output_index": 0, "delta": "think"},
    )
    deltas = [
        (e.delta_type, e.text)
        for e in await _parse("openai_responses", raw)
        if isinstance(e, PartDeltaEvent)
    ]
    assert deltas == [("reasoning", "think")]


@pytest.mark.parametrize(
    ("name", "error"),
    [
        (
            "failed",
            ErrorEvent(status=500, message="The model failed to generate a response."),
        ),
        (
            "error_midstream",
            ErrorEvent(
                status=500, message="The server had an error while processing your request."
            ),
        ),
    ],
)
async def test_responses_failures_carry_the_status_of_the_upstream_code(
    name: str, error: ErrorEvent
) -> None:
    [got] = [
        e
        for e in await _parse("openai_responses", load_fixture("openai_responses", name))
        if isinstance(e, ErrorEvent)
    ]
    assert got == error


async def test_responses_reasoning_signature_precedes_its_stop() -> None:
    events = await _parse(
        "openai_responses", load_fixture("openai_responses", "reasoning_encrypted_tool")
    )
    reasoning = next(
        e.index for e in events if isinstance(e, PartStartEvent) and e.part_type == "reasoning"
    )
    tail = [
        e
        for e in events
        if isinstance(e, (PartDeltaEvent, PartStopEvent)) and e.index == reasoning
    ][-2:]
    assert tail == [
        PartDeltaEvent(
            index=reasoning,
            delta_type="signature",
            text="rs1#gAAAAABoENCRYPTEDREASONING01@rs_enc_01",
        ),
        PartStopEvent(index=reasoning),
    ]


async def test_anthropic_redacted_thinking_is_redacted_reasoning_signed_with_its_data() -> None:
    raw = (
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"redacted_thinking","data":"EmwKAhgBEgy3va3pzix"}}\n\n'
        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    )
    assert await _parse("anthropic", raw) == [
        PartStartEvent(index=0, part_type="reasoning", redacted=True),
        PartDeltaEvent(index=0, delta_type="signature", text="EmwKAhgBEgy3va3pzix"),
        PartStopEvent(index=0),
    ]


async def test_chat_refusal_is_its_own_part() -> None:
    raw = _sse(
        {"model": "m", "choices": [{"index": 0, "delta": {"refusal": "I can't."}}]},
    )
    events = await _parse("openai_chat", raw)
    assert [e for e in events if isinstance(e, (PartStartEvent, PartDeltaEvent))] == [
        PartStartEvent(index=0, part_type="refusal"),
        PartDeltaEvent(index=0, delta_type="refusal", text="I can't."),
    ]


async def test_chat_tool_deltas_find_their_call_by_id_index_or_position() -> None:
    def call(tc: dict[str, object]) -> dict[str, object]:
        return {"model": "m", "choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]}

    raw = _sse(
        call({"index": 0, "id": "call_a", "function": {"name": "f", "arguments": '{"x":'}}),
        # The id again without the index: still call_a.
        call({"id": "call_a", "function": {"arguments": " 1"}}),
        call({"id": "call_b", "function": {"name": "g", "arguments": "{"}}),
        # Neither: the call last named.
        call({"function": {"arguments": "}"}}),
        call({"index": 0, "function": {"arguments": "}"}}),
        # A new id at an index call_a holds: a new call (LiteLLM's relay of Gemini).
        call({"index": 0, "id": "call_c", "function": {"name": "h", "arguments": "[]"}}),
    )
    events = await _parse("openai_chat", raw)
    starts = [(e.index, e.call_id) for e in events if isinstance(e, PartStartEvent)]
    assert starts == [(0, "call_a"), (1, "call_b"), (2, "call_c")]
    args: dict[int, str] = {}
    for e in events:
        if isinstance(e, PartDeltaEvent):
            args[e.index] = args.get(e.index, "") + e.text
    assert args == {0: '{"x": 1}', 1: "{}", 2: "[]"}


# An upstream whose start names no model or id says so with null.
_NULL_STARTS: dict[Format, bytes] = {
    "anthropic": b'event: message_start\ndata: {"type":"message_start","message":{"id":null,"model":null}}\n\n',
    "openai_chat": b'data: {"id":null,"model":null,"choices":[]}\n\n',
    "openai_responses": b'data: {"type":"response.created","response":{"id":null,"model":null}}\n\n',
}
_NULL_REPLIES: dict[Format, dict[str, object]] = {
    "anthropic": {"id": None, "model": None, "content": [], "stop_reason": "end_turn"},
    "openai_chat": {
        "id": None,
        "model": None,
        "choices": [{"message": {}, "finish_reason": "stop"}],
    },
    "openai_responses": {"id": None, "model": None, "status": "completed", "output": []},
}


@pytest.mark.parametrize("fmt", list(_NULL_STARTS))
async def test_a_null_model_or_id_parses_as_empty(fmt: Format) -> None:
    [start] = [e for e in await _parse(fmt, _NULL_STARTS[fmt]) if isinstance(e, MessageStartEvent)]
    assert (start.id, start.model) == ("", "")
    reply = PARSE_RESPONSE[fmt](dict(_NULL_REPLIES[fmt]))
    assert (reply.id, reply.model) == ("", "")
