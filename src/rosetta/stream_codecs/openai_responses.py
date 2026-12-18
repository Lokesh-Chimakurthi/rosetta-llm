"""OpenAI Responses streaming codec — semantic event parse/render via IR events."""

from __future__ import annotations

import itertools
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal

import orjson

from rosetta import usage as usage_rules
from rosetta.codecs import reasoning_carrier
from rosetta.errors import error_type_for, upstream_error_status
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

type _Kind = Literal["text", "refusal", "reasoning", "tool_call"]

_DELTAS: dict[str, _Kind] = {
    "response.output_text.delta": "text",
    "response.refusal.delta": "refusal",
    "response.reasoning_summary_text.delta": "reasoning",
    "response.reasoning_text.delta": "reasoning",
    "response.reasoning.delta": "reasoning",
    "response.function_call_arguments.delta": "tool_call",
}
# A `.done` event and the field holding its part's full text.
_DONES: dict[str, tuple[_Kind, str]] = {
    "response.output_text.done": ("text", "text"),
    "response.refusal.done": ("refusal", "refusal"),
    "response.reasoning_summary_text.done": ("reasoning", "text"),
    "response.reasoning_text.done": ("reasoning", "text"),
    "response.function_call_arguments.done": ("tool_call", "arguments"),
}
_DELTA_TYPE: dict[_Kind, Literal["text", "refusal", "reasoning", "json"]] = {
    "text": "text",
    "refusal": "refusal",
    "reasoning": "reasoning",
    "tool_call": "json",
}
_CONTENT_KINDS: dict[str, _Kind] = {"output_text": "text", "refusal": "refusal"}


class _Parser:
    """Responses events to IR events, one upstream event at a time.

    An output item maps to one IR part per kind of content it carries (a
    message can hold text and a refusal), each opened on its first
    announcement or delta and stopped only by the item's
    `response.output_item.done`.
    """

    def __init__(self) -> None:
        self._indices = itertools.count()
        self._parts: dict[tuple[int, _Kind], int] = {}
        self._with_delta: set[int] = set()
        self._saw_tool_call = False

    def _open(
        self, item: int, kind: _Kind, *, call_id: str | None = None, name: str | None = None
    ) -> list[CanonicalStreamEvent]:
        if (item, kind) in self._parts:
            return []
        index = self._parts[(item, kind)] = next(self._indices)
        if kind == "tool_call":
            self._saw_tool_call = True
        return [PartStartEvent(index=index, part_type=kind, call_id=call_id, name=name)]

    def _delta(self, item: int, kind: _Kind, text: str) -> list[CanonicalStreamEvent]:
        events = [] if kind == "tool_call" else self._open(item, kind)
        index = self._parts.get((item, kind), UNSTARTED_PART)
        self._with_delta.add(index)
        return [*events, PartDeltaEvent(index=index, delta_type=_DELTA_TYPE[kind], text=text)]

    def _full_text(self, item: int, kind: _Kind, text: object) -> list[CanonicalStreamEvent]:
        """A part's full text, as one delta when no delta carried it."""
        index = self._parts.get((item, kind))
        if (
            not isinstance(text, str)
            or not text
            or (index is not None and index in self._with_delta)
        ):
            return []
        return self._delta(item, kind, text)

    def _item_done(self, item_index: int, item: dict[str, Any]) -> list[CanonicalStreamEvent]:
        events: list[CanonicalStreamEvent] = []
        kind = item.get("type")
        if kind == "function_call":
            events += self._open(
                item_index, "tool_call", call_id=item.get("call_id"), name=item.get("name")
            )
            events += self._full_text(item_index, "tool_call", item.get("arguments"))
        elif kind == "message":
            for content in item.get("content") or []:
                content_kind = _CONTENT_KINDS.get(content.get("type", ""))
                if content_kind is not None:
                    field = "text" if content_kind == "text" else "refusal"
                    events += self._full_text(item_index, content_kind, content.get(field))
        elif kind == "reasoning":
            encrypted = item.get("encrypted_content")
            index = self._parts.get((item_index, "reasoning"))
            if index is not None and isinstance(encrypted, str) and encrypted:
                # The <encrypted>@<id> carrier Anthropic clients send back as the signature.
                signature = f"{encrypted}@{item.get('id') or ''}"
                events.append(PartDeltaEvent(index=index, delta_type="signature", text=signature))
        for (owner, _), index in sorted(self._parts.items(), key=lambda kv: kv[1]):
            if owner == item_index:
                events.append(PartStopEvent(index=index))
        return events

    def feed(self, data: dict[str, Any]) -> list[CanonicalStreamEvent]:
        kind = data.get("type", "")
        item_index = data.get("output_index", -1)
        if kind == "response.created":
            resp = data.get("response") or {}
            start = MessageStartEvent(id=str(resp.get("id") or ""), model=resp.get("model", ""))
            return [with_raw(start, data)]
        if kind == "response.output_item.added":
            item = data.get("item") or {}
            if item.get("type") == "function_call":
                return self._open(
                    item_index, "tool_call", call_id=item.get("call_id"), name=item.get("name")
                )
            if item.get("type") == "reasoning":
                return self._open(item_index, "reasoning")
            return []
        if kind == "response.content_part.added":
            content_kind = _CONTENT_KINDS.get((data.get("part") or {}).get("type", ""))
            return [] if content_kind is None else self._open(item_index, content_kind)
        if kind in _DELTAS:
            text = data.get("delta")
            return (
                self._delta(item_index, _DELTAS[kind], text)
                if isinstance(text, str) and text
                else []
            )
        if kind in _DONES:
            part_kind, field = _DONES[kind]
            return self._full_text(item_index, part_kind, data.get(field))
        if kind == "response.output_item.done":
            return self._item_done(item_index, data.get("item") or {})
        if kind in ("response.completed", "response.incomplete"):
            return self._terminal(data)
        if kind == "response.failed":
            error = (data.get("response") or {}).get("error")
            fields = error if isinstance(error, dict) else {}
            return [_error(fields.get("code"), fields.get("message"), data)]
        if kind == "error":
            nested = data.get("error") if isinstance(data.get("error"), dict) else {}
            code = data.get("code") or nested.get("code") or nested.get("type")
            return [_error(code, data.get("message") or nested.get("message"), data)]
        return []

    def _terminal(self, data: dict[str, Any]) -> list[CanonicalStreamEvent]:
        resp = data.get("response") or {}
        status = resp.get("status") or data["type"].removeprefix("response.")
        reason = from_responses(
            status,
            (resp.get("incomplete_details") or {}).get("reason"),
            has_tool_calls=self._saw_tool_call,
        )
        if reason is None:
            return [ErrorEvent(status=502, message=f"upstream response {status}")]
        usage = resp.get("usage")
        delta = MessageDeltaEvent(
            stop=StopInfo(reason=reason, raw=status),
            usage=usage_rules.from_responses(usage) if isinstance(usage, dict) else None,
        )
        return [with_raw(delta, data), MessageStopEvent()]


def _error(code: object, message: object, raw: dict[str, Any]) -> ErrorEvent:
    error = ErrorEvent(status=upstream_error_status(code), message=str(message or ""))
    return with_raw(error, raw)


async def parse(chunks: AsyncGenerator[bytes]) -> AsyncGenerator[CanonicalStreamEvent]:
    """Parse an OpenAI Responses event stream into canonical IR events.

    `[DONE]` is ignored: OpenAI's API ends after its terminal event without
    one, and `ensure_terminal` ends the stream at the terminal either way.
    """
    parser = _Parser()
    async with aclosing(sse_events(chunks)) as events:
        async for sse in events:
            if sse.data == "[DONE]":
                continue
            try:
                data = orjson.loads(sse.data)
            except orjson.JSONDecodeError:
                continue
            if isinstance(data, dict):
                for event in parser.feed(data):
                    yield event


def render(
    events: AsyncGenerator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncGenerator[bytes]:
    return encoded(render_events(events, options))


def _event(payload: dict[str, Any]) -> OutboundEvent:
    return OutboundEvent(payload["type"], payload)


_ITEM_PREFIX = {"text": "msg", "refusal": "msg", "tool_call": "fc", "reasoning": "rs"}
_DELTA_EVENTS = {
    "text": "response.output_text.delta",
    "refusal": "response.refusal.delta",
    "json": "response.function_call_arguments.delta",
    "reasoning": "response.reasoning_summary_text.delta",
}


@dataclass(slots=True)
class _Reasoning:
    """A reasoning item while it streams: its summary, and the signature for its done event."""

    item_id: str
    redacted: bool
    summary: str = ""
    signature: str = ""

    def item(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "type": "reasoning",
            "id": self.item_id,
            "summary": [{"type": "summary_text", "text": self.summary}] if self.summary else [],
        }
        if self.signature:
            encrypted, reasoning_id = reasoning_carrier.to_responses(
                self.signature, redacted=self.redacted
            )
            item["encrypted_content"] = encrypted
            if reasoning_id:
                item["id"] = reasoning_id
        return item


async def render_events(
    events: AsyncGenerator[CanonicalStreamEvent], options: RenderOptions
) -> AsyncGenerator[OutboundEvent]:
    """Render canonical IR events as Responses stream events.

    `output_index` is this renderer's own, 0, 1, 2… per item, and each item
    gets a fresh `msg_`/`fc_`/`rs_` id. The response id is the upstream's
    when MessageStart carries one.
    """
    model = options.requested_model
    response_id = f"resp_{uuid.uuid4().hex}"
    output_index: dict[int, int] = {}
    reasoning: dict[int, _Reasoning] = {}

    async with aclosing(events) as source:
        async for event in source:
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
                output_index[event.index] = len(output_index)
                item_id = f"{_ITEM_PREFIX[event.part_type]}_{uuid.uuid4().hex}"
                item: dict[str, Any]
                if event.part_type in ("text", "refusal"):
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
                    reasoning[event.index] = _Reasoning(item_id, redacted=event.redacted)
                yield _event(
                    {
                        "type": "response.output_item.added",
                        "output_index": output_index[event.index],
                        "item": item,
                    }
                )
            elif isinstance(event, PartDeltaEvent):
                if event.delta_type == "signature":
                    if event.index in reasoning:
                        reasoning[event.index].signature += event.text
                    continue
                if event.delta_type == "reasoning" and event.index in reasoning:
                    reasoning[event.index].summary += event.text
                yield _event(
                    {
                        "type": _DELTA_EVENTS[event.delta_type],
                        "output_index": output_index[event.index],
                        "delta": event.text,
                    }
                )
            elif isinstance(event, PartStopEvent):
                done: dict[str, Any] = {
                    "type": "response.output_item.done",
                    "output_index": output_index[event.index],
                }
                if (state := reasoning.pop(event.index, None)) is not None:
                    done["item"] = state.item()
                yield _event(done)
            elif isinstance(event, MessageDeltaEvent):
                if event.stop is None:
                    continue
                status, incomplete_reason = to_responses(event.stop.reason)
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
                            "usage": usage_rules.to_responses(event.usage or Usage()),
                        },
                    }
                )
            elif isinstance(event, MessageStopEvent):
                yield OutboundEvent(None, "[DONE]")
            elif isinstance(event, ErrorEvent):
                kind = error_type_for("openai_responses", event.status)
                yield _event({"type": "error", "error": {"type": kind, "message": event.message}})
