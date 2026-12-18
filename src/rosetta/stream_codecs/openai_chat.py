"""OpenAI Chat Completions streaming codec — SSE parse/render via IR events."""

from __future__ import annotations

import itertools
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any, Literal

import orjson

from rosetta import usage as usage_rules
from rosetta.errors import error_body, upstream_error_status
from rosetta.ir.events import (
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
from rosetta.stop_reasons import from_chat, to_chat
from rosetta.stream_codecs import RenderOptions, encoded


def _tool_key(
    tc: dict[str, Any],
    last: int | str | None,
    by_id: dict[str, int | str],
    by_index: dict[int, int | str],
) -> int | str:
    """Which tool call a `tool_calls` delta belongs to.

    OpenAI sends a call's `id` on its first delta and `index` on every delta;
    other servers break one rule or the other. An id the stream has not seen
    starts a new call even at an index another call holds (LiteLLM relays
    Gemini's parallel calls all at index 0, BerriAI/litellm#54650), and an id
    seen before maps back to its call. An index without an id continues the
    call that index last named, and a delta with neither continues the last call.
    """
    raw_index = tc.get("index")
    index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else None
    raw_id = tc.get("id")
    call_id = raw_id if isinstance(raw_id, str) and raw_id else None
    if call_id is not None:
        key = by_id.setdefault(call_id, call_id)
    elif index is not None:
        key = by_index.get(index, index)
    else:
        return last if last is not None else 0
    if index is not None:
        by_index[index] = key
    return key


async def parse(chunks: AsyncGenerator[bytes]) -> AsyncGenerator[CanonicalStreamEvent]:
    """Parse OpenAI Chat SSE byte stream into canonical IR events.

    Each part gets the next index of a per-stream counter: text and reasoning
    alternate as separate parts, and each tool call is its own. The finish
    chunk and each usage-bearing chunk become a MessageDeltaEvent and [DONE]
    a MessageStopEvent; `ensure_terminal` merges and completes the terminal.
    """
    indices = itertools.count()
    started = False
    # The open text or reasoning part: (kind, IR index).
    flowing: tuple[str, int] | None = None
    # Upstream tool call (see `_tool_key`) -> IR index, until the finish chunk closes them.
    tools: dict[int | str, int] = {}
    last_tool: int | str | None = None
    tool_ids: dict[str, int | str] = {}
    tool_indices: dict[int, int | str] = {}
    saw_tool_call = False

    async with aclosing(sse_events(chunks)) as events:
        async for sse in events:
            if sse.data == "[DONE]":
                yield MessageStopEvent()
                continue
            try:
                data = orjson.loads(sse.data)
            except orjson.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            if not started:
                started = True
                yield with_raw(
                    MessageStartEvent(id=str(data.get("id") or ""), model=data.get("model", "")),
                    data,
                )

            if "error" in data and not data.get("choices"):
                err = data["error"]
                fields = err if isinstance(err, dict) else {"message": err}
                yield with_raw(
                    ErrorEvent(
                        status=upstream_error_status(fields.get("code"), fields.get("type")),
                        message=str(fields.get("message") or ""),
                    ),
                    data,
                )
                continue

            # Usage may ride any chunk: a choices-empty one (OpenAI with
            # include_usage), the finish chunk, or one holding an empty delta (LiteLLM).
            usage_data = data.get("usage")
            if isinstance(usage_data, dict) and usage_data:
                yield MessageDeltaEvent(usage=usage_rules.from_chat(usage_data))

            choices = data.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}

            flows: tuple[tuple[Literal["reasoning", "text", "refusal"], object], ...] = (
                ("reasoning", delta.get("reasoning_content") or delta.get("reasoning")),
                ("text", delta.get("content")),
                ("refusal", delta.get("refusal")),
            )
            for kind, text in flows:
                if not text:
                    continue
                if flowing is None or flowing[0] != kind:
                    if flowing is not None:
                        yield PartStopEvent(index=flowing[1])
                    flowing = (kind, next(indices))
                    yield PartStartEvent(index=flowing[1], part_type=kind)
                yield with_raw(
                    PartDeltaEvent(index=flowing[1], delta_type=kind, text=str(text)), data
                )

            for tc in delta.get("tool_calls") or []:
                upstream_index = _tool_key(tc, last_tool, tool_ids, tool_indices)
                last_tool = upstream_index
                func = tc.get("function") or {}
                if upstream_index not in tools:
                    if flowing is not None:
                        yield PartStopEvent(index=flowing[1])
                        flowing = None
                    tools[upstream_index] = next(indices)
                    saw_tool_call = True
                    yield with_raw(
                        PartStartEvent(
                            index=tools[upstream_index],
                            part_type="tool_call",
                            call_id=tc.get("id", ""),
                            name=func.get("name", ""),
                        ),
                        data,
                    )
                args = func.get("arguments")
                if args:
                    yield with_raw(
                        PartDeltaEvent(index=tools[upstream_index], delta_type="json", text=args),
                        data,
                    )

            finish = choice.get("finish_reason")
            if finish:
                if flowing is not None:
                    yield PartStopEvent(index=flowing[1])
                    flowing = None
                for index in tools.values():
                    yield PartStopEvent(index=index)
                tools.clear()
                yield MessageDeltaEvent(
                    stop=StopInfo(
                        reason=from_chat(finish, has_tool_calls=saw_tool_call), raw=finish
                    )
                )


def render(
    events: AsyncGenerator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncGenerator[bytes]:
    return encoded(render_events(events, options))


async def render_events(
    events: AsyncGenerator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncGenerator[OutboundEvent]:
    """Render canonical IR events as Chat Completions chunks.

    Expects the `ensure_terminal` contract. `tool_calls[].index` is this
    renderer's own, 0, 1, 2… per tool part. The finish chunk carries only
    finish_reason; with `options.include_usage` a chunk with `choices: []`
    and the usage follows it, before [DONE]. A stream that ends in error
    ends with the error object, as OpenAI's do: no finish_reason, no [DONE].
    """
    model = options.requested_model
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    sent_role = False
    tool_index: dict[int, int] = {}
    usage = Usage()
    finish = "stop"

    def chunk(choices: list[dict[str, Any]], **fields: Any) -> OutboundEvent:
        return OutboundEvent(
            None,
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": choices,
                **fields,
            },
        )

    def delta_chunk(delta: dict[str, Any]) -> OutboundEvent:
        return chunk([{"index": 0, "delta": delta}])

    def with_role(delta: dict[str, Any]) -> dict[str, Any]:
        nonlocal sent_role
        if sent_role:
            return delta
        sent_role = True
        return {"role": "assistant", **delta}

    async with aclosing(events) as source:
        async for event in source:
            if isinstance(event, MessageStartEvent):
                model = event.model or options.requested_model
            elif isinstance(event, PartStartEvent):
                if event.part_type == "tool_call":
                    tool_index[event.index] = len(tool_index)
                    call = {
                        "index": tool_index[event.index],
                        "id": event.call_id or "",
                        "type": "function",
                        "function": {"name": event.name or "", "arguments": ""},
                    }
                    yield delta_chunk(with_role({"tool_calls": [call]}))
                elif event.part_type == "text" and not sent_role:
                    # A role-only chunk first, for clients that expect it.
                    yield delta_chunk(with_role({"content": ""}))
            elif isinstance(event, PartDeltaEvent):
                if event.delta_type == "text":
                    yield delta_chunk(with_role({"content": event.text}))
                elif event.delta_type == "json":
                    call = {
                        "index": tool_index[event.index],
                        "function": {"arguments": event.text},
                    }
                    yield delta_chunk({"tool_calls": [call]})
                elif event.delta_type == "reasoning":
                    yield delta_chunk(with_role({"reasoning_content": event.text}))
                elif event.delta_type == "refusal":
                    yield delta_chunk(with_role({"refusal": event.text}))
            elif isinstance(event, MessageDeltaEvent):
                if event.usage is not None:
                    usage = event.usage
                if event.stop is not None:
                    finish = to_chat(event.stop.reason)
            elif isinstance(event, MessageStopEvent):
                yield chunk([{"index": 0, "delta": {}, "finish_reason": finish}])
                if options.include_usage:
                    yield chunk([], usage=usage_rules.to_chat(usage))
                yield OutboundEvent(None, "[DONE]")
            elif isinstance(event, ErrorEvent):
                yield OutboundEvent(None, error_body("openai_chat", event.status, event.message))
