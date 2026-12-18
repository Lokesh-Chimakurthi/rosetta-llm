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
from rosetta.sse import sse_events
from rosetta.stop_reasons import OPENAI_CHAT_STOP_IN as _STOP_IN
from rosetta.stop_reasons import OPENAI_CHAT_STOP_OUT as _STOP_OUT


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
            yield with_raw(MessageStartEvent(model=data.get("model", "")), data)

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


def _sse(payload: dict[str, Any]) -> bytes:
    return b"data: " + orjson.dumps(payload) + b"\n\n"


async def render(events: AsyncIterator[CanonicalStreamEvent]) -> AsyncIterator[bytes]:
    """Render canonical IR events into OpenAI Chat SSE bytes.

    Expects the `ensure_terminal` contract. A stream that ends in error ends
    with the error object, as OpenAI's do: no finish_reason, no [DONE].
    """
    model = ""
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    sent_role = False
    tool_index_map: dict[int, int] = {}  # IR index → OpenAI tool_calls[].index
    final_usage: Usage | None = None
    final_finish: str | None = None

    def base_chunk() -> dict[str, Any]:
        return {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}}],
        }

    async for event in events:
        if isinstance(event, MessageStartEvent):
            model = event.model

        elif isinstance(event, PartStartEvent):
            if event.part_type == "tool_call":
                next_idx = len(tool_index_map)
                tool_index_map[event.index] = next_idx
                delta: dict[str, Any] = {
                    "tool_calls": [
                        {
                            "index": next_idx,
                            "id": event.call_id or "",
                            "type": "function",
                            "function": {"name": event.name or "", "arguments": ""},
                        }
                    ]
                }
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                chunk = base_chunk()
                chunk["choices"][0]["delta"] = delta
                yield _sse(chunk)
            elif event.part_type == "text" and not sent_role:
                # Emit role-only chunk for clients that expect it.
                chunk = base_chunk()
                chunk["choices"][0]["delta"] = {"role": "assistant", "content": ""}
                sent_role = True
                yield _sse(chunk)

        elif isinstance(event, PartDeltaEvent):
            if event.delta_type == "text":
                delta = {"content": event.text}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                chunk = base_chunk()
                chunk["choices"][0]["delta"] = delta
                yield _sse(chunk)
            elif event.delta_type == "json":
                oai_idx = tool_index_map.get(event.index, 0)
                chunk = base_chunk()
                chunk["choices"][0]["delta"] = {
                    "tool_calls": [{"index": oai_idx, "function": {"arguments": event.text}}]
                }
                yield _sse(chunk)
            elif event.delta_type == "reasoning":
                delta = {"reasoning_content": event.text}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                chunk = base_chunk()
                chunk["choices"][0]["delta"] = delta
                yield _sse(chunk)

        elif isinstance(event, MessageDeltaEvent):
            if event.usage:
                final_usage = event.usage
            if event.stop:
                final_finish = _STOP_OUT.get(
                    event.stop.normalized, event.stop.provider_raw or "stop"
                )

        elif isinstance(event, MessageStopEvent):
            chunk = base_chunk()
            chunk["choices"][0]["finish_reason"] = final_finish or "stop"
            if final_usage:
                chunk["usage"] = {
                    "prompt_tokens": final_usage.input_tokens,
                    "completion_tokens": final_usage.output_tokens,
                    "total_tokens": final_usage.input_tokens + final_usage.output_tokens,
                }
            yield _sse(chunk)
            yield b"data: [DONE]\n\n"

        elif isinstance(event, ErrorEvent):
            yield _sse({"error": {"message": event.message, "type": event.error_type}})
