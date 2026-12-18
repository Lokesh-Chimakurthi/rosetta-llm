"""Server-sent events: one decoder for upstream streams, one encoder for client streams.

Decoding follows the WHATWG event-stream parsing rules
(https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream),
with one tolerance: `flush` dispatches a final event that has no blank line
after it, where the spec discards it, because some upstreams end that way.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

import orjson

# The largest event an upstream may send: a Responses `response.completed` holds the
# whole reply, about 0.5 MB for 128k output tokens, so this leaves 30 times that.
MAX_EVENT_BYTES = 16 * 1024 * 1024

_LINE_END = re.compile(rb"\r\n|\r|\n")
_TEXT_LINE_END = re.compile(r"\r\n|\r|\n")
_BOM = "\ufeff"


@dataclass(frozen=True, slots=True)
class SSEEvent:
    """One dispatched event; `event` is None when the stream named no type."""

    event: str | None
    data: str


@dataclass(frozen=True, slots=True)
class OutboundEvent:
    """One event for a client: `data` is a JSON object, or text sent verbatim (`[DONE]`)."""

    name: str | None
    data: Mapping[str, Any] | str


class EventTooLarge(ValueError):
    """An upstream event outgrew MAX_EVENT_BYTES; its stream cannot be read safely."""

    def __init__(self) -> None:
        super().__init__(f"upstream stream event exceeded {MAX_EVENT_BYTES} bytes; stream aborted")


class SSEDecoder:
    """Incremental event-stream parser: bytes in any chunking, events out.

    Cost is linear in input size: each byte is scanned once, and a line split
    across chunks is accumulated, never re-copied per event. The bytes one
    event holds (its data lines so far and the line being read) are bounded
    by MAX_EVENT_BYTES: past it, EventTooLarge.
    """

    def __init__(self) -> None:
        self._line = bytearray()
        # A chunk ended in CR: an LF opening the next chunk completes that CRLF.
        self._after_cr = False
        self._at_start = True
        self._event: str | None = None
        self._data: list[str] | None = None
        self._data_size = 0

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        if not chunk:
            return []
        out: list[SSEEvent] = []
        start = 0
        if self._after_cr and chunk.startswith(b"\n"):
            start = 1
        self._after_cr = False
        for match in _LINE_END.finditer(chunk, start):
            self._hold(chunk[start : match.start()])
            self._process(bytes(self._line), out)
            self._line.clear()
            start = match.end()
        self._hold(chunk[start:])
        if chunk.endswith(b"\r"):
            self._after_cr = True
        return out

    def flush(self) -> list[SSEEvent]:
        """Dispatch what the stream left pending at its end."""
        out: list[SSEEvent] = []
        if self._line:
            self._process(bytes(self._line), out)
            self._line.clear()
        self._dispatch(out)
        return out

    def _hold(self, piece: bytes) -> None:
        self._line += piece
        if self._data_size + len(self._line) > MAX_EVENT_BYTES:
            raise EventTooLarge

    def _process(self, raw: bytes, out: list[SSEEvent]) -> None:
        line = raw.decode("utf-8", errors="replace")
        if self._at_start:
            self._at_start = False
            line = line.removeprefix(_BOM)
        if not line:
            self._dispatch(out)
            return
        if line.startswith(":"):
            return
        name, colon, value = line.partition(":")
        if colon:
            value = value.removeprefix(" ")
        if name == "data":
            if self._data is None:
                self._data = []
            self._data.append(value)
            self._data_size += len(raw)
        elif name == "event":
            self._event = value

    def _dispatch(self, out: list[SSEEvent]) -> None:
        if self._data is not None:
            out.append(SSEEvent(self._event or None, "\n".join(self._data)))
        self._event = None
        self._data = None
        self._data_size = 0


async def sse_events(chunks: AsyncGenerator[bytes]) -> AsyncGenerator[SSEEvent]:
    """The events of an upstream byte stream, in order, ending with the flushed tail."""
    decoder = SSEDecoder()
    async with aclosing(chunks) as source:
        async for chunk in source:
            for event in decoder.feed(chunk):
                yield event
    for event in decoder.flush():
        yield event


def encode_sse(ev: OutboundEvent) -> bytes:
    """One event as event-stream bytes; an `event:` line only when it has a name."""
    head = b"event: " + ev.name.encode() + b"\n" if ev.name else b""
    if isinstance(ev.data, str):
        # A line break inside a data line would end it early; each line gets its own field.
        lines = _TEXT_LINE_END.split(ev.data)
        body = b"".join(b"data: " + line.encode() + b"\n" for line in lines)
    else:
        body = b"data: " + orjson.dumps(ev.data) + b"\n"
    return head + body + b"\n"
