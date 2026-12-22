"""Anthropic Messages API codec — parse/render to/from canonical IR.

Lossless reasoning round-trip: Responses' `(encrypted_content, id)` pair is
encoded into Anthropic's `signature` field as `<encrypted>@<id>`. Decoded
on parse by splitting on the *last* `@`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any, assert_never

import orjson

from rosetta import usage as usage_rules
from rosetta.codecs import content as shared
from rosetta.codecs import reasoning_carrier, response_format
from rosetta.codecs import tools as tool_rules
from rosetta.codecs.request_fields import anthropic_user_id, untranslated
from rosetta.codecs.target import RenderTarget
from rosetta.ir.request import (
    Base64Source,
    CacheControl,
    CanonicalRequest,
    ContentPart,
    DocumentPart,
    FileSource,
    ImagePart,
    MediaSource,
    Message,
    OpaquePart,
    ReasoningConfig,
    ReasoningPart,
    RefusalPart,
    SamplingConfig,
    TextPart,
    TextSource,
    Tool,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
    UrlSource,
)
from rosetta.ir.response import CanonicalResponse
from rosetta.stop_reasons import StopReason, from_anthropic, to_anthropic

# Anthropic requires max_tokens. `Route.request_body` adds this below the
# configured defaults, so a `request_defaults` value replaces it.
RENDER_FALLBACKS: Mapping[str, Any] = {"max_tokens": 4096}

_TRANSLATED_FIELDS = frozenset(
    {
        "model",
        "messages",
        "system",
        "tools",
        "tool_choice",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop_sequences",
        "thinking",
        "output_config",
        "stream",
        "metadata",
    }
)


_TRANSLATED_NESTED = {
    "metadata": ("user_id",),
    "output_config": ("effort", "format"),
    "thinking": ("type", "budget_tokens"),
}


def _arguments_to_text(input_value: Any) -> str:
    if isinstance(input_value, str):
        return input_value
    if input_value is None:
        return "{}"
    return orjson.dumps(input_value).decode()


def _arguments_from_text(text: str) -> dict[str, Any]:
    """Tool arguments as the object Anthropic requires; anything else is kept under `raw_arguments`."""
    if not text:
        return {}
    try:
        arguments = orjson.loads(text)
    except orjson.JSONDecodeError:
        arguments = None
    return arguments if isinstance(arguments, dict) else {"raw_arguments": text}


def _parse_source(source: Mapping[str, Any]) -> MediaSource | None:
    match source.get("type"):
        case "base64":
            return Base64Source(
                media_type=source.get("media_type", ""), data=source.get("data", "")
            )
        case "url":
            return UrlSource(url=source.get("url", ""))
        case "file":
            return FileSource(file_id=source.get("file_id", ""), origin="anthropic")
        case "text":
            return TextSource(text=source.get("data", ""))
        case "content":
            content = source.get("content")
            if isinstance(content, str):
                return TextSource(text=content)
            blocks = [b for b in content or [] if isinstance(b, dict)]
            if all(b.get("type") == "text" for b in blocks):
                return TextSource(text="\n\n".join(b.get("text", "") for b in blocks))
            return None
        case _:
            return None


def _parse_content_block(block: dict[str, Any]) -> ContentPart:
    block_type = block.get("type", "")
    cc = CacheControl.from_wire(block.get("cache_control"))
    if block_type == "text":
        return TextPart(text=block.get("text", ""), cache_control=cc)
    if block_type in ("image", "document"):
        source = _parse_source(block.get("source") or {})
        if source is None:
            return OpaquePart(block_type=block_type, cache_control=cc)
        if block_type == "image":
            return ImagePart(source=source, cache_control=cc)
        return DocumentPart(source=source, title=block.get("title"), cache_control=cc)
    if block_type == "tool_use":
        return ToolCallPart(
            call_id=block.get("id", ""),
            name=block.get("name", ""),
            arguments_json_text=_arguments_to_text(block.get("input")),
            cache_control=cc,
        )
    if block_type == "tool_result":
        content = block.get("content") or []
        return ToolResultPart(
            call_id=block.get("tool_use_id", ""),
            content_parts=(
                [TextPart(text=content)]
                if isinstance(content, str)
                else [_parse_content_block(item) for item in content if isinstance(item, dict)]
            ),
            is_error=bool(block.get("is_error", False)),
            cache_control=cc,
        )
    if block_type == "thinking":
        signature = block.get("signature", "")
        encrypted, rid = reasoning_carrier.decode_signature(signature)
        return ReasoningPart(
            visibility="visible",
            text=block.get("thinking", ""),
            signature=signature,
            encrypted_content=encrypted,
            reasoning_id=rid,
        )
    if block_type == "redacted_thinking":
        return ReasoningPart(visibility="redacted", signature=block.get("data", ""))
    return OpaquePart(block_type=block_type, cache_control=cc)


def _tool_use_block(part: ToolCallPart, call_id: str) -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": call_id,
        "name": part.name,
        "input": _arguments_from_text(part.arguments_json_text),
    }


def _reasoning_block(part: ReasoningPart) -> dict[str, Any]:
    if part.visibility == "redacted":
        return {"type": "redacted_thinking", "data": part.signature}
    signature = part.signature or reasoning_carrier.encode_signature(
        part.encrypted_content, part.reasoning_id
    )
    return {"type": "thinking", "thinking": part.text, "signature": signature}


def _text_block(text: str) -> dict[str, Any] | None:
    # Anthropic refuses empty and whitespace-only text blocks.
    return {"type": "text", "text": text} if text.strip() else None


def _image_block(part: ImagePart) -> dict[str, Any] | None:
    match part.source:
        case Base64Source() | UrlSource() as source:
            return {"type": "image", "source": source.model_dump()}
        case FileSource() | TextSource():
            return None
        case unreachable:
            assert_never(unreachable)


def _document_block(part: DocumentPart) -> dict[str, Any] | None:
    source: dict[str, Any]
    if (text := shared.plain_text(part)) is not None:
        source = {"type": "text", "media_type": "text/plain", "data": text}
    elif isinstance(part.source, UrlSource) or (
        isinstance(part.source, Base64Source) and part.source.media_type == "application/pdf"
    ):
        source = part.source.model_dump()
    else:
        return None
    block: dict[str, Any] = {"type": "document", "source": source}
    if title := part.title or part.filename:
        block["title"] = title
    return block


_INVALID_ID_CHARACTER = re.compile(r"[^A-Za-z0-9_-]")


def _tool_id(call_id: str, unnamed: int) -> str:
    """`call_id` as Anthropic accepts it; `unnamed` counts the calls so far without an id."""
    if not call_id:
        return "toolu_" + hashlib.sha256(f"unnamed:{unnamed}".encode()).hexdigest()[:16]
    return _INVALID_ID_CHARACTER.sub("_", call_id)


class _RequestBlocks:
    """Renders the content blocks of one request.

    Holds the request's tool ids: Anthropic takes only `[A-Za-z0-9_-]` in
    them, and some servers issue others (`functions.f:0`). A call and its
    result go through the same rule, so they still match; calls without an
    id pair up in order with the results without one.
    """

    def __init__(self, target: RenderTarget) -> None:
        self._target = target
        self._unnamed_calls = 0
        self._unnamed_results = 0

    def render(self, parts: Sequence[ContentPart]) -> list[dict[str, Any]]:
        return [block for part in parts if (block := self._block(part)) is not None]

    def _block(self, part: ContentPart) -> dict[str, Any] | None:
        block: dict[str, Any] | None
        match part:
            case TextPart() | RefusalPart():
                block = _text_block(part.text)
            case ImagePart():
                block = _image_block(part) or self._omitted(part)
            case DocumentPart():
                block = _document_block(part) or self._omitted(part)
            case ToolCallPart():
                self._unnamed_calls += not part.call_id
                block = _tool_use_block(part, _tool_id(part.call_id, self._unnamed_calls))
            case ToolResultPart():
                self._unnamed_results += not part.call_id
                block = self._tool_result(part, _tool_id(part.call_id, self._unnamed_results))
            case ReasoningPart():
                return _reasoning_block(part)
            case OpaquePart():
                block = self._omitted(part)
            case unreachable:
                assert_never(unreachable)
        if block is not None and part.cache_control is not None:
            block["cache_control"] = part.cache_control.to_wire()
        return block

    def _omitted(self, part: ContentPart) -> dict[str, Any]:
        return {"type": "text", "text": shared.omitted(part, self._target)}

    def _tool_result(self, part: ToolResultPart, call_id: str) -> dict[str, Any]:
        content: str | list[dict[str, Any]] = self.render(part.content_parts)
        if len(part.content_parts) == 1 and isinstance(only := part.content_parts[0], TextPart):
            content = only.text
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": call_id,
            "content": content,
        }
        if part.is_error:
            block["is_error"] = True
        return block


def _render_response_part(part: ContentPart) -> dict[str, Any] | None:
    match part:
        case TextPart() | RefusalPart():
            return {"type": "text", "text": part.text} if part.text else None
        case ToolCallPart():
            # Verbatim: the client's tool results and auto mode verdicts name it.
            return _tool_use_block(part, part.call_id)
        case ReasoningPart():
            return _reasoning_block(part)
        case _:
            return None


def parse_request(payload: dict[str, Any]) -> CanonicalRequest:
    messages: list[Message] = []
    for msg in payload.get("messages", []):
        role = msg.get("role", "user")
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content", "")
        parts: list[ContentPart] = []
        if isinstance(content, str):
            parts.append(TextPart(text=content))
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    parts.append(_parse_content_block(block))
        messages.append(Message(role=role, parts=parts))

    system_raw = payload.get("system")
    system: str | list[TextPart] | None
    if isinstance(system_raw, str):
        system = system_raw
    elif isinstance(system_raw, list):
        system = [
            TextPart(
                text=b.get("text", ""),
                cache_control=CacheControl.from_wire(b.get("cache_control")),
            )
            if isinstance(b, dict)
            else TextPart(text=str(b))
            for b in system_raw
        ]
    else:
        system = None

    tools = [_parse_tool(t) for t in payload.get("tools") or [] if isinstance(t, dict)]

    reasoning = ReasoningConfig()
    thinking = payload.get("thinking")
    if isinstance(thinking, dict):
        ttype = thinking.get("type")
        if ttype in ("enabled", "adaptive", "disabled"):
            reasoning.thinking_type = ttype
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int):
            reasoning.budget_tokens = budget
    output_config = payload.get("output_config") or {}
    effort = output_config.get("effort")
    if effort in ("low", "medium", "high", "xhigh", "max"):
        reasoning.effort = effort

    tool_choice = payload.get("tool_choice")
    one_at_a_time = isinstance(tool_choice, dict) and tool_choice.get("disable_parallel_tool_use")

    return CanonicalRequest(
        source_format="anthropic",
        model=payload.get("model", ""),
        messages=messages,
        system=system,
        tools=tools,
        tool_choice=_parse_tool_choice(tool_choice),
        parallel_tool_calls=False if one_at_a_time else None,
        max_output_tokens=payload.get("max_tokens"),
        sampling=SamplingConfig(
            temperature=payload.get("temperature"),
            top_p=payload.get("top_p"),
            top_k=payload.get("top_k"),
        ),
        stop_sequences=list(payload.get("stop_sequences") or []),
        reasoning=reasoning,
        stream=bool(payload.get("stream", False)),
        response_format=response_format.from_anthropic(output_config.get("format")),
        user_id=(payload.get("metadata") or {}).get("user_id"),
        untranslated=untranslated(payload, _TRANSLATED_FIELDS, _TRANSLATED_NESTED),
    )


def _enforce_tool_result_ordering(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic requires tool_result blocks to precede text in user messages."""
    tool_results = [p for p in parts if p.get("type") == "tool_result"]
    others = [p for p in parts if p.get("type") != "tool_result"]
    return tool_results + others


def render_request(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any]:
    body: dict[str, Any] = {"model": ir.model, "messages": []}
    if ir.max_output_tokens:
        body["max_tokens"] = ir.max_output_tokens

    blocks = _RequestBlocks(target)
    pending_tool_results: list[dict[str, Any]] = []

    if ir.system is not None:
        if isinstance(ir.system, list):
            body["system"] = blocks.render(ir.system)
        else:
            body["system"] = ir.system

    for msg in ir.messages:
        if msg.role == "system":
            continue

        if msg.role == "tool":
            pending_tool_results += blocks.render(msg.parts)
            continue

        rendered = blocks.render(msg.parts)

        if msg.role == "user":
            content = pending_tool_results + rendered
            pending_tool_results = []
            content = _enforce_tool_result_ordering(content)
            if content:
                body["messages"].append({"role": "user", "content": content})
        elif msg.role == "assistant" and rendered:
            if pending_tool_results:
                body["messages"].append(
                    {
                        "role": "user",
                        "content": _enforce_tool_result_ordering(pending_tool_results),
                    }
                )
                pending_tool_results = []
            body["messages"].append({"role": "assistant", "content": rendered})

    if pending_tool_results:
        body["messages"].append(
            {"role": "user", "content": _enforce_tool_result_ordering(pending_tool_results)}
        )

    body.update(_render_tools(ir, target))

    if ir.sampling.temperature is not None:
        body["temperature"] = ir.sampling.temperature
    if ir.sampling.top_p is not None:
        body["top_p"] = ir.sampling.top_p
    if ir.sampling.top_k is not None:
        body["top_k"] = ir.sampling.top_k

    if ir.stop_sequences:
        body["stop_sequences"] = ir.stop_sequences

    # Reasoning / thinking
    if ir.reasoning.thinking_type == "disabled":
        body["thinking"] = {"type": "disabled"}
    elif ir.reasoning.budget_tokens or ir.reasoning.thinking_type:
        thinking_obj: dict[str, Any] = {"type": ir.reasoning.thinking_type or "enabled"}
        if ir.reasoning.budget_tokens:
            thinking_obj["budget_tokens"] = ir.reasoning.budget_tokens
        body["thinking"] = thinking_obj
    if ir.reasoning.effort:
        body.setdefault("output_config", {})["effort"] = ir.reasoning.effort

    if (output_format := response_format.to_anthropic(ir, target)) is not None:
        body.setdefault("output_config", {})["format"] = output_format

    if (user_id := anthropic_user_id(ir, target)) is not None:
        body["metadata"] = {"user_id": user_id}
    if ir.metadata:
        target.drop("metadata")
    if ir.prompt_cache_key is not None:
        target.drop("prompt_cache_key")
    if ir.sampling.seed is not None:
        target.drop("seed")
    if ir.stream:
        body["stream"] = True

    target.drop(*ir.untranslated, *ir.openai.to_wire())

    return body


_CLIENT_TOOL_FIELDS = ("type", "name", "description", "input_schema", "strict", "cache_control")
_WEB_SEARCH_FIELDS = (
    "type",
    "name",
    "allowed_domains",
    "blocked_domains",
    "user_location",
    "cache_control",
)
# The oldest version, which every model with web search accepts.
_WEB_SEARCH_TYPE = "web_search_20250305"


def _parse_tool(tool: dict[str, Any]) -> Tool:
    cc = CacheControl.from_wire(tool.get("cache_control"))
    tool_type = tool.get("type") or "custom"
    if tool_type == "custom":
        return Tool(
            name=tool.get("name", ""),
            description=tool.get("description") or "",
            input_schema=tool.get("input_schema") or {},
            strict=tool.get("strict"),
            untranslated=tool_rules.unknown_fields(tool, _CLIENT_TOOL_FIELDS),
            cache_control=cc,
        )
    return Tool(
        name=tool_rules.hosted_name(tool_type, tool.get("name")),
        hosted_type=tool_type,
        web_search=tool_rules.web_search(tool_type, tool, tool),
        untranslated=tool_rules.unknown_fields(tool, _WEB_SEARCH_FIELDS),
        cache_control=cc,
    )


def _render_tool(tool: Tool) -> dict[str, Any]:
    body: dict[str, Any]
    if tool.web_search is not None:
        settings = tool.web_search.model_dump(exclude_none=True)
        body = {"type": _WEB_SEARCH_TYPE, "name": tool.name, **settings}
    else:
        body = {
            "name": tool.name,
            "input_schema": tool.input_schema or {"type": "object", "properties": {}},
        }
        if tool.description:
            body["description"] = tool.description
        if tool.strict:
            body["strict"] = True
    if tool.cache_control is not None:
        body["cache_control"] = tool.cache_control.to_wire()
    return body


def _parse_tool_choice(value: object) -> ToolChoice | None:
    if not isinstance(value, dict):
        return None
    if value.get("type") == "tool":
        return ToolChoice(mode="tool", name=value.get("name"))
    return ToolChoice(mode=tool_rules.mode(value.get("type")))


def _render_tools(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any]:
    """`tools` and `tool_choice`; Anthropic has no `allowed` list, so only those tools are sent."""
    tools, choice = tool_rules.selected(ir, target, searches=True)
    if not tools:
        return {}
    rendered: dict[str, Any] | None = None
    match choice:
        case None:
            pass
        case ToolChoice(mode="tool"):
            rendered = {"type": "tool", "name": choice.name}
        case ToolChoice(mode="required"):
            rendered = {"type": "any"}
        case _:
            rendered = {"type": choice.mode}
    if choice is not None and choice.allowed is not None:
        tools = [t for t in tools if t.name in choice.allowed]
        if not tools:
            return {}
    if ir.parallel_tool_calls is False and (choice is None or choice.mode != "none"):
        rendered = {**(rendered or {"type": "auto"}), "disable_parallel_tool_use": True}
    body: dict[str, Any] = {"tools": [_render_tool(t) for t in tools]}
    return body if rendered is None else {**body, "tool_choice": rendered}


def parse_response(payload: dict[str, Any]) -> CanonicalResponse:
    parts: list[ContentPart] = [
        _parse_content_block(block)
        for block in payload.get("content", [])
        if isinstance(block, dict)
    ]
    output_messages = [Message(role="assistant", parts=parts)] if parts else []

    stop_reason = payload.get("stop_reason") or ""
    usage_data = payload.get("usage", {}) or {}

    return CanonicalResponse(
        id=str(payload.get("id") or ""),
        model=str(payload.get("model") or ""),
        output_messages=output_messages,
        stop=from_anthropic(stop_reason, stop_sequence=payload.get("stop_sequence")),
        usage=usage_rules.from_anthropic(usage_data),
    )


def render_response(ir: CanonicalResponse) -> dict[str, Any]:
    parts = [part for msg in ir.output_messages for part in msg.parts]
    content = [block for part in parts if (block := _render_response_part(part)) is not None]
    stop = ir.stop.reason
    # Anthropic has no refusal content: a refusal is text, and the stop says refusal.
    if stop is StopReason.END_TURN and any(isinstance(p, RefusalPart) for p in parts):
        stop = StopReason.REFUSAL

    return {
        "id": ir.id,
        "type": "message",
        "role": "assistant",
        "model": ir.model,
        "content": content,
        "stop_reason": to_anthropic(stop),
        "stop_sequence": ir.stop.stop_sequence,
        "usage": usage_rules.to_anthropic(ir.usage),
    }
