"""OpenAI Responses streaming codec — semantic event parse/render via IR events."""

from __future__ import annotations

import itertools
import uuid
from collections.abc import AsyncIterator
from typing import Any

import orjson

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
)
from rosetta.ir.helpers import with_raw
from rosetta.ir.response import StopInfo, Usage
from rosetta.sse import OutboundEvent, sse_events
from rosetta.stop_reasons import from_responses, to_responses
from rosetta.stream_codecs import RenderOptions, encoded

MAX_WHITESPACE_RUN = 20


async def parse(chunks: AsyncIterator[bytes]) -> AsyncIterator[CanonicalStreamEvent]:
    """Parse OpenAI Responses semantic event stream into canonical IR events."""
    indices = itertools.count()
    # Upstream output_index -> IR part index.
    items: dict[int, int] = {}
    current_item = -1
    ws_counters: dict[int, int] = {}
    saw_tool_call = False

    def part(data: dict[str, Any]) -> int:
        return items.get(data.get("output_index", current_item), UNSTARTED_PART)

    async for sse in sse_events(chunks):
        data_str = sse.data
        # The Responses API ends after response.completed/incomplete with no
        # [DONE]; compatible servers that send one end at the same point.
        if data_str == "[DONE]":
            yield MessageStopEvent()
            continue

        try:
            data = orjson.loads(data_str)
        except orjson.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue

        evt_type = data.get("type", "")

        if evt_type == "response.created":
            resp = data.get("response", {}) or {}
            yield with_raw(
                MessageStartEvent(id=str(resp.get("id") or ""), model=resp.get("model", "")),
                data,
            )

        elif evt_type == "response.output_item.added":
            item = data.get("item", {}) or {}
            current_item = data.get("output_index", 0)
            items[current_item] = next(indices)
            current_item_index = items[current_item]
            item_type = item.get("type", "")
            if item_type == "message":
                yield with_raw(PartStartEvent(index=current_item_index, part_type="text"), data)
            elif item_type == "function_call":
                saw_tool_call = True
                ws_counters[current_item_index] = 0
                yield with_raw(
                    PartStartEvent(
                        index=current_item_index,
                        part_type="tool_call",
                        call_id=item.get("call_id", ""),
                        name=item.get("name", ""),
                    ),
                    data,
                )
            elif item_type == "reasoning":
                yield with_raw(
                    PartStartEvent(index=current_item_index, part_type="reasoning"), data
                )

        elif evt_type == "response.output_text.delta":
            delta_text = data.get("delta", "")
            if delta_text:
                yield with_raw(
                    PartDeltaEvent(
                        index=part(data),
                        delta_type="text",
                        text=delta_text,
                    ),
                    data,
                )

        elif evt_type == "response.output_text.done":
            yield with_raw(PartStopEvent(index=part(data)), data)

        elif evt_type == "response.reasoning_summary_text.delta":
            delta_text = data.get("delta", "")
            if delta_text:
                yield with_raw(
                    PartDeltaEvent(
                        index=part(data),
                        delta_type="reasoning",
                        text=delta_text,
                    ),
                    data,
                )

        elif evt_type == "response.reasoning_summary_text.done":
            yield with_raw(PartStopEvent(index=part(data)), data)

        elif evt_type == "response.function_call_arguments.delta":
            idx = part(data)
            delta_text = data.get("delta", "")
            if not delta_text:
                continue
            if delta_text.strip() == "":
                ws_counters[idx] = ws_counters.get(idx, 0) + len(delta_text)
                if ws_counters[idx] > MAX_WHITESPACE_RUN:
                    yield with_raw(
                        ErrorEvent(
                            error_type="invalid_request_error",
                            message="Runaway whitespace in tool call arguments",
                        ),
                        data,
                    )
                    continue
            else:
                ws_counters[idx] = 0
            yield with_raw(PartDeltaEvent(index=idx, delta_type="json", text=delta_text), data)

        elif evt_type in (
            "response.function_call_arguments.done",
            "response.output_item.done",
        ):
            yield with_raw(PartStopEvent(index=part(data)), data)

        elif evt_type in ("response.completed", "response.incomplete"):
            resp = data.get("response", {}) or {}
            usage_data = resp.get("usage", {}) or {}
            in_details = usage_data.get("input_tokens_details", {}) or {}
            out_details = usage_data.get("output_tokens_details", {}) or {}
            status = resp.get("status") or evt_type.removeprefix("response.")
            reason = from_responses(
                status,
                (resp.get("incomplete_details") or {}).get("reason"),
                has_tool_calls=saw_tool_call,
            )
            if reason is None:
                yield ErrorEvent(error_type="api_error", message=f"upstream response {status}")
                continue
            yield with_raw(
                MessageDeltaEvent(
                    stop=StopInfo(reason=reason, raw=status),
                    usage=Usage(
                        input_tokens=int(usage_data.get("input_tokens", 0) or 0),
                        output_tokens=int(usage_data.get("output_tokens", 0) or 0),
                        cache_read_input_tokens=int(in_details.get("cached_tokens", 0) or 0),
                        reasoning_tokens=int(out_details.get("reasoning_tokens", 0) or 0),
                    ),
                ),
                data,
            )
            yield MessageStopEvent()

        elif evt_type == "response.failed":
            err = (data.get("response", {}) or {}).get("error", {}) or {}
            yield with_raw(
                ErrorEvent(
                    error_type=err.get("type", "response_failed"),
                    message=err.get("message", ""),
                ),
                data,
            )

        elif evt_type == "error":
            err = data.get("error", {}) or {}
            yield with_raw(
                ErrorEvent(
                    error_type=err.get("type", "error"),
                    message=err.get("message", ""),
                ),
                data,
            )


def render(
    events: AsyncIterator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncIterator[bytes]:
    return encoded(render_events(events, options))


def _event(payload: dict[str, Any]) -> OutboundEvent:
    return OutboundEvent(payload["type"], payload)


_ITEM_PREFIX = {"text": "msg", "tool_call": "fc", "reasoning": "rs"}


async def render_events(
    events: AsyncIterator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncIterator[OutboundEvent]:
    """Render canonical IR events as Responses stream events.

    `output_index` is this renderer's own, 0, 1, 2… per item, and each item
    gets a fresh `msg_`/`fc_`/`rs_` id. The response id is the upstream's
    when MessageStart carries one.
    """
    model = options.requested_model
    response_id = f"resp_{uuid.uuid4().hex}"
    output_index: dict[int, int] = {}

    async for event in events:
        if isinstance(event, MessageStartEvent):
            model = event.model or options.requested_model
            response_id = event.id or response_id
            yield _event(
                {
                    "type": "response.created",
                    "response": {
                        "id": response_id,
                        "object": "response",
                        "model": model,
                        "status": "in_progress",
                        "output": [],
                    },
                }
            )
        elif isinstance(event, PartStartEvent):
            prefix = _ITEM_PREFIX.get(event.part_type)
            if prefix is None:
                continue
            output_index[event.index] = len(output_index)
            item_id = f"{prefix}_{uuid.uuid4().hex}"
            item: dict[str, Any]
            if event.part_type == "text":
                item = {
                    "type": "message",
                    "id": item_id,
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                }
            elif event.part_type == "tool_call":
                item = {
                    "type": "function_call",
                    "id": item_id,
                    "call_id": event.call_id or "",
                    "name": event.name or "",
                    "arguments": "",
                    "status": "in_progress",
                }
            else:
                item = {"type": "reasoning", "id": item_id, "summary": []}
            yield _event(
                {
                    "type": "response.output_item.added",
                    "output_index": output_index[event.index],
                    "item": item,
                }
            )
        elif isinstance(event, PartDeltaEvent):
            kind = {
                "text": "response.output_text.delta",
                "json": "response.function_call_arguments.delta",
                "reasoning": "response.reasoning_summary_text.delta",
            }.get(event.delta_type)
            if kind is not None and event.index in output_index:
                yield _event(
                    {"type": kind, "output_index": output_index[event.index], "delta": event.text}
                )
        elif isinstance(event, PartStopEvent):
            if event.index in output_index:
                yield _event(
                    {
                        "type": "response.output_item.done",
                        "output_index": output_index[event.index],
                    }
                )
        elif isinstance(event, MessageDeltaEvent):
            if event.stop is None:
                continue
            status, incomplete_reason = to_responses(event.stop.reason)
            usage = event.usage
            yield _event(
                {
                    "type": f"response.{status}",
                    "response": {
                        "id": response_id,
                        "object": "response",
                        "model": model,
                        "status": status,
                        **(
                            {"incomplete_details": {"reason": incomplete_reason}}
                            if incomplete_reason
                            else {}
                        ),
                        "usage": {
                            "input_tokens": usage.input_tokens if usage else 0,
                            "output_tokens": usage.output_tokens if usage else 0,
                            "total_tokens": (usage.input_tokens + usage.output_tokens)
                            if usage
                            else 0,
                        },
                    },
                }
            )
        elif isinstance(event, MessageStopEvent):
            yield OutboundEvent(None, "[DONE]")
        elif isinstance(event, ErrorEvent):
            yield _event(
                {"type": "error", "error": {"type": event.error_type, "message": event.message}}
            )
