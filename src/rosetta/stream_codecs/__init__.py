"""Streaming parse/render codecs for each API format."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from rosetta.sse import OutboundEvent, encode_sse


@dataclass(frozen=True, slots=True)
class RenderOptions:
    """What a stream renderer needs from the client's request.

    `include_usage` is the Chat client's `stream_options.include_usage`;
    `requested_model` the model id the client sent, the fallback when the
    upstream names none.
    """

    include_usage: bool
    requested_model: str


async def encoded(events: AsyncIterator[OutboundEvent]) -> AsyncIterator[bytes]:
    """`events` framed as event-stream bytes, one event per chunk."""
    async for event in events:
        yield encode_sse(event)
