"""The stream contract every translated stream is held to, between parse and render.

Renderers can then trust their input: one MessageStart first, each part
started once and stopped at most once, and exactly one MessageDelta and one
MessageStop at the end of a successful stream, or an ErrorEvent last.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing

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
from rosetta.observability import request_log
from rosetta.stop_reasons import StopInfo

INCOMPLETE_MESSAGE = "upstream stream ended before completion"


def merge_usage(held: Usage | None, reported: Usage) -> Usage:
    """`held` with every field `reported` sets replacing it: the last value seen wins per field."""
    if held is None:
        return reported
    return held.model_copy(update={f: getattr(reported, f) for f in reported.model_fields_set})


async def ensure_terminal(
    events: AsyncGenerator[CanonicalStreamEvent], *, requested_model: str
) -> AsyncGenerator[CanonicalStreamEvent]:
    """Enforce the stream contract on `events`.

    - MessageStart is first and names a model: when the upstream's first
      event is something else, one is synthesized with `requested_model`
      (also the model of an upstream start that names none), and a later
      upstream MessageStart is dropped (the start already sent carries id
      and model).
    - A PartStart for an index already used, and a PartDelta or PartStop for
      a part not open, are dropped.
    - Upstream MessageDeltas are merged, not forwarded: `stop` is the first
      non-null one, `usage` the last value seen per field. At MessageStop or
      the end of input, open parts are stopped, then the merged MessageDelta
      and one MessageStop end the stream.
    - Without stop information the stream ends in ErrorEvent(`api_error`)
      instead: a stop reason is never fabricated.
    - An ErrorEvent is the last event.

    Each dropped event increments `request_log().dropped_events`.
    """
    rec = request_log()
    started = False
    used: set[int] = set()
    # Insertion-ordered, so leftover parts are stopped in the order they started.
    open_parts: dict[int, None] = {}
    stop: StopInfo | None = None
    usage: Usage | None = None

    async with aclosing(events) as source:
        async for event in source:
            if isinstance(event, MessageStartEvent):
                if started:
                    rec.dropped_events += 1
                    continue
                started = True
                yield event if event.model else event.model_copy(update={"model": requested_model})
                continue
            if not started:
                if isinstance(event, PingEvent):
                    # A ping before the start breaks no rule: no client needs it.
                    continue
                started = True
                yield MessageStartEvent(model=requested_model)

            if isinstance(event, PartStartEvent):
                if event.index in used:
                    rec.dropped_events += 1
                    continue
                used.add(event.index)
                open_parts[event.index] = None
                yield event
            elif isinstance(event, PartDeltaEvent):
                if event.index not in open_parts:
                    rec.dropped_events += 1
                    continue
                yield event
            elif isinstance(event, PartStopEvent):
                if event.index not in open_parts:
                    rec.dropped_events += 1
                    continue
                del open_parts[event.index]
                yield event
            elif isinstance(event, MessageDeltaEvent):
                if stop is None:
                    stop = event.stop
                if event.usage is not None:
                    usage = merge_usage(usage, event.usage)
            elif isinstance(event, MessageStopEvent):
                break
            elif isinstance(event, ErrorEvent):
                yield event
                return
            else:
                yield event

    if not started:
        yield MessageStartEvent(model=requested_model)
    if stop is None:
        yield ErrorEvent(status=502, message=INCOMPLETE_MESSAGE)
        return
    for index in open_parts:
        yield PartStopEvent(index=index)
    yield MessageDeltaEvent(stop=stop, usage=usage)
    yield MessageStopEvent()
