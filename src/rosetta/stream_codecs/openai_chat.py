"""OpenAI Chat Completions streaming codec — SSE parse/render via IR events."""

from __future__ import annotations

import itertools
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import orjson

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
from rosetta.stop_reasons import OPENAI_CHAT_STOP_IN as _STOP_IN
from rosetta.stop_reasons import OPENAI_CHAT_STOP_OUT as _STOP_OUT
from rosetta.stream_codecs import RenderOptions, encoded


def _usage(usage_data: dict[str, Any]) -> Usage:
    """IR usage holding only the fields this chunk reports.

    `ensure_terminal` merges usage per field, so a later usage-only chunk can
    add cache or reasoning detail to totals the finish chunk carried.
    """
    prompt_details = usage_data.get("prompt_tokens_details") or {}
    completion_details = usage_data.get("completion_tokens_details") or {}
    reported: dict[str, int] = {}
    if "prompt_tokens" in usage_data:
        reported["input_tokens"] = int(usage_data["prompt_tokens"] or 0)
    if "completion_tokens" in usage_data:
        reported["output_tokens"] = int(usage_data["completion_tokens"] or 0)
    if "cached_tokens" in prompt_details:
        reported["cache_read_input_tokens"] = int(prompt_details["cached_tokens"] or 0)
    if "cache_write_tokens" in prompt_details:
        reported["cache_creation_input_tokens"] = int(prompt_details["cache_write_tokens"] or 0)
    if "reasoning_tokens" in completion_details:
        reported["reasoning_tokens"] = int(completion_details["reasoning_tokens"] or 0)
    return Usage(**reported)


async def parse(chunks: AsyncIterator[bytes]) -> AsyncIterator[CanonicalStreamEvent]:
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
    # Upstream tool_calls[].index -> IR index, until the finish chunk closes them.
    tools: dict[int, int] = {}

    async for sse in sse_events(chunks):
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
            yield with_raw(
                ErrorEvent(
                    error_type=str(err.get("type", "error")),
                    message=str(err.get("message", "")),
                ),
                data,
            )
            continue

        # Usage may ride any chunk: a choices-empty one (OpenAI with
        # include_usage), the finish chunk, or one holding an empty delta (LiteLLM).
        usage_data = data.get("usage")
        if isinstance(usage_data, dict) and usage_data:
            yield MessageDeltaEvent(usage=_usage(usage_data))

        choices = data.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}

        for kind, text in (
            ("reasoning", delta.get("reasoning_content") or delta.get("reasoning")),
            ("text", delta.get("content")),
        ):
            if not text:
                continue
            if flowing is None or flowing[0] != kind:
                if flowing is not None:
                    yield PartStopEvent(index=flowing[1])
                flowing = (kind, next(indices))
                yield PartStartEvent(index=flowing[1], part_type=kind)
            yield with_raw(PartDeltaEvent(index=flowing[1], delta_type=kind, text=str(text)), data)

        for tc in delta.get("tool_calls") or []:
            upstream_index = int(tc.get("index", 0))
            func = tc.get("function") or {}
            if upstream_index not in tools:
                if flowing is not None:
                    yield PartStopEvent(index=flowing[1])
                    flowing = None
                tools[upstream_index] = next(indices)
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
                stop=StopInfo(normalized=_STOP_IN.get(finish, finish), provider_raw=finish)
            )


def _usage_payload(usage: Usage) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }


def render(
    events: AsyncIterator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncIterator[bytes]:
    return encoded(render_events(events, options))


async def render_events(
    events: AsyncIterator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncIterator[OutboundEvent]:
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

    async for event in events:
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
                call = {"index": tool_index[event.index], "function": {"arguments": event.text}}
                yield delta_chunk({"tool_calls": [call]})
            elif event.delta_type == "reasoning":
                yield delta_chunk(with_role({"reasoning_content": event.text}))
        elif isinstance(event, MessageDeltaEvent):
            if event.usage is not None:
                usage = event.usage
            if event.stop is not None:
                finish = _STOP_OUT.get(event.stop.normalized, event.stop.provider_raw or "stop")
        elif isinstance(event, MessageStopEvent):
            yield chunk([{"index": 0, "delta": {}, "finish_reason": finish}])
            if options.include_usage:
                yield chunk([], usage=_usage_payload(usage))
            yield OutboundEvent(None, "[DONE]")
        elif isinstance(event, ErrorEvent):
            yield OutboundEvent(
                None, {"error": {"message": event.message, "type": event.error_type}}
            )
