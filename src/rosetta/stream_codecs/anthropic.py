"""Anthropic Messages streaming codec — SSE parse/render via IR events.

`wrap_with_ping` injects a synthetic ping event when the upstream is silent
for `interval` seconds, so Anthropic SDK clients don't disconnect during
slow upstream generation.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import uuid
from collections.abc import AsyncIterator
from typing import Any

import orjson

from rosetta import usage as usage_rules
from rosetta.ir.events import (
    UNSTARTED_PART,
    CanonicalStreamEvent,
    ErrorEvent,
    MessageDeltaEvent,
    MessageStartEvent,
    MessageStopEvent,
    PartDeltaEvent,
    PartStartEvent,
    PartStopEvent,
    PartType,
    PingEvent,
)
from rosetta.ir.helpers import with_raw
from rosetta.ir.response import StopInfo, Usage
from rosetta.sse import OutboundEvent, encode_sse, sse_events
from rosetta.stop_reasons import StopReason, from_anthropic, to_anthropic
from rosetta.stream_codecs import RenderOptions, encoded

_CLIENT_BLOCKS: dict[str, PartType] = {
    "text": "text",
    "thinking": "reasoning",
    # Its opaque `data` travels as the reasoning part's signature.
    "redacted_thinking": "reasoning",
    "tool_use": "tool_call",
}


async def parse(chunks: AsyncIterator[bytes]) -> AsyncIterator[CanonicalStreamEvent]:
    """Parse Anthropic SSE byte stream into canonical IR events.

    `message_start` reports the prompt and cache counts, `message_delta` the
    output count and sometimes cumulative prompt counts; the delta's usage
    is their merge, a field the delta reports winning.
    """
    indices = itertools.count()
    # Upstream block index -> IR part index, while that block is open.
    open_blocks: dict[int, int] = {}
    ignored_blocks: set[int] = set()
    current_block = -1
    start_usage: dict[str, Any] = {}

    async for sse in sse_events(chunks):
        try:
            data = orjson.loads(sse.data)
        except orjson.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        evt = sse.event or data.get("type", "")

        if evt == "message_start":
            msg = data.get("message", {}) or {}
            start_usage = msg.get("usage") or {}
            yield with_raw(
                MessageStartEvent(id=str(msg.get("id") or ""), model=msg.get("model", "")), msg
            )
        elif evt == "content_block_start":
            block = data.get("content_block", {}) or {}
            current_block = data.get("index", 0)
            btype = block.get("type", "")
            part_type = _CLIENT_BLOCKS.get(btype)
            if part_type is None:
                # server_tool_use, web_search_tool_result, mcp_tool_use and the like ran
                # upstream: the client has nothing to call, so they emit no part.
                ignored_blocks.add(current_block)
                continue
            ignored_blocks.discard(current_block)
            index = open_blocks[current_block] = next(indices)
            yield with_raw(
                PartStartEvent(
                    index=index,
                    part_type=part_type,
                    call_id=block.get("id") if btype == "tool_use" else None,
                    name=block.get("name") if btype == "tool_use" else None,
                ),
                block,
            )
            if btype == "redacted_thinking":
                yield PartDeltaEvent(
                    index=index, delta_type="signature", text=str(block.get("data") or "")
                )
        elif evt == "content_block_delta":
            upstream_index = data.get("index", current_block)
            if upstream_index in ignored_blocks:
                continue
            idx = open_blocks.get(upstream_index, UNSTARTED_PART)
            delta = data.get("delta", {}) or {}
            dtype = delta.get("type", "")
            if dtype == "text_delta":
                yield PartDeltaEvent(index=idx, delta_type="text", text=delta.get("text", ""))
            elif dtype == "input_json_delta":
                yield PartDeltaEvent(
                    index=idx, delta_type="json", text=delta.get("partial_json", "")
                )
            elif dtype == "thinking_delta":
                yield PartDeltaEvent(
                    index=idx, delta_type="reasoning", text=delta.get("thinking", "")
                )
            elif dtype == "signature_delta":
                yield PartDeltaEvent(
                    index=idx, delta_type="signature", text=delta.get("signature", "")
                )
        elif evt == "content_block_stop":
            upstream_index = data.get("index", current_block)
            if upstream_index in ignored_blocks:
                ignored_blocks.discard(upstream_index)
                continue
            yield PartStopEvent(index=open_blocks.pop(upstream_index, UNSTARTED_PART))
        elif evt == "message_delta":
            delta = data.get("delta", {}) or {}
            reported = {k: v for k, v in (data.get("usage") or {}).items() if v is not None}
            stop_reason = delta.get("stop_reason")
            stop = (
                StopInfo(
                    reason=from_anthropic(stop_reason),
                    raw=stop_reason,
                    stop_sequence=delta.get("stop_sequence"),
                )
                if isinstance(stop_reason, str) and stop_reason
                else None
            )
            usage = usage_rules.from_anthropic({**start_usage, **reported})
            yield MessageDeltaEvent(stop=stop, usage=usage)
        elif evt == "message_stop":
            yield MessageStopEvent()
        elif evt == "ping":
            yield PingEvent()
        elif evt == "error":
            err = data.get("error", {}) or {}
            yield with_raw(
                ErrorEvent(
                    error_type=err.get("type", "error"),
                    message=err.get("message", ""),
                ),
                err,
            )


# Anthropic SDK clients drop a stream that is silent for too long.
PING_INTERVAL_S = 15.0
PING_EVENT = encode_sse(OutboundEvent("ping", {"type": "ping"}))


_DELTA_TYPE_MAP = {
    "text": "text_delta",
    # Anthropic has no refusal content: a refusal is text, and the stop says refusal.
    "refusal": "text_delta",
    "json": "input_json_delta",
    "reasoning": "thinking_delta",
}


def _message_delta_payload(event: MessageDeltaEvent, *, refused: bool) -> dict[str, Any]:
    delta_data: dict[str, Any] = {}
    if event.stop:
        reason = event.stop.reason
        if refused and reason is StopReason.END_TURN:
            reason = StopReason.REFUSAL
        delta_data["stop_reason"] = to_anthropic(reason)
        delta_data["stop_sequence"] = event.stop.stop_sequence
    # An upstream that reported no usage still gets the counts Anthropic clients read.
    usage = usage_rules.to_anthropic(event.usage or Usage())
    return {"type": "message_delta", "delta": delta_data, "usage": usage}


def render(
    events: AsyncIterator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncIterator[bytes]:
    return encoded(render_events(events, options))


async def render_events(
    events: AsyncIterator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncIterator[OutboundEvent]:
    """Render canonical IR events as Anthropic Messages stream events.

    Expects the `ensure_terminal` contract: one MessageDelta right before
    MessageStop, or an ErrorEvent last. Content-block indices are this
    renderer's own, 0, 1, 2… in PartStart order.
    """
    wire_index: dict[int, int] = {}
    next_wire_index = 0
    signatures: dict[int, str] = {}
    refused = False

    async for event in events:
        if isinstance(event, MessageStartEvent):
            # All four usage fields zeroed: signals prompt-caching support to
            # clients (LiteLLM precedent) without buffering content.
            yield OutboundEvent(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": event.id or f"msg_{uuid.uuid4().hex[:24]}",
                        "type": "message",
                        "role": "assistant",
                        "model": event.model or options.requested_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        },
                    },
                },
            )
        elif isinstance(event, PartStartEvent):
            block: dict[str, Any]
            if event.part_type == "tool_call":
                block = {
                    "type": "tool_use",
                    "id": event.call_id or "",
                    "name": event.name or "",
                    "input": {},
                }
            elif event.part_type == "reasoning":
                block = {"type": "thinking", "thinking": "", "signature": ""}
            else:
                block = {"type": "text", "text": ""}
            refused = refused or event.part_type == "refusal"
            wire_index[event.index] = next_wire_index
            next_wire_index += 1
            yield OutboundEvent(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": wire_index[event.index],
                    "content_block": block,
                },
            )
        elif isinstance(event, PartDeltaEvent):
            if event.delta_type == "signature":
                signatures[event.index] = signatures.get(event.index, "") + event.text
                continue
            dt = _DELTA_TYPE_MAP[event.delta_type]
            delta: dict[str, Any] = {"type": dt}
            if dt == "text_delta":
                delta["text"] = event.text
            elif dt == "input_json_delta":
                delta["partial_json"] = event.text
            else:
                delta["thinking"] = event.text
            yield OutboundEvent(
                "content_block_delta",
                {"type": "content_block_delta", "index": wire_index[event.index], "delta": delta},
            )
        elif isinstance(event, PartStopEvent):
            index = wire_index.pop(event.index)
            # Anthropic sends a block's signature as its last delta, right before the stop.
            if (signature := signatures.pop(event.index, None)) is not None:
                yield OutboundEvent(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "signature_delta", "signature": signature},
                    },
                )
            yield OutboundEvent(
                "content_block_stop", {"type": "content_block_stop", "index": index}
            )
        elif isinstance(event, MessageDeltaEvent):
            yield OutboundEvent("message_delta", _message_delta_payload(event, refused=refused))
        elif isinstance(event, MessageStopEvent):
            yield OutboundEvent("message_stop", {"type": "message_stop"})
        elif isinstance(event, PingEvent):
            yield OutboundEvent("ping", {"type": "ping"})
        elif isinstance(event, ErrorEvent):
            yield OutboundEvent(
                "error",
                {
                    "type": "error",
                    "error": {"type": event.error_type, "message": event.message},
                },
            )


async def wrap_with_ping(
    events: AsyncIterator[CanonicalStreamEvent],
    interval: float = PING_INTERVAL_S,
) -> AsyncIterator[CanonicalStreamEvent]:
    """Inject ping events when the source is silent for `interval` seconds.

    Uses a producer task feeding a queue so the source generator is never
    cancelled mid-await — only its consumer is parked on the queue.
    """
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def producer() -> None:
        try:
            async for ev in events:
                await queue.put(("event", ev))
            await queue.put(("end", None))
        except Exception as exc:  # noqa: BLE001 - forwarded to the consumer, which re-raises it
            await queue.put(("error", exc))

    task = asyncio.create_task(producer())
    try:
        while True:
            try:
                kind, value = await asyncio.wait_for(queue.get(), timeout=interval)
            except TimeoutError:
                yield PingEvent()
                continue
            if kind == "event":
                yield value
            elif kind == "end":
                return
            elif kind == "error":
                raise value
    finally:
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
