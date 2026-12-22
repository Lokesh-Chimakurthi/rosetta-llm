"""OpenAI Chat Completions API codec — parse/render to/from canonical IR."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from typing import Any, assert_never

from rosetta import usage as usage_rules
from rosetta.codecs import content as shared
from rosetta.codecs import response_format
from rosetta.codecs import tools as tool_rules
from rosetta.codecs.request_fields import chat_safety_identifier, untranslated
from rosetta.codecs.target import RenderTarget
from rosetta.ir.request import (
    Base64Source,
    CacheControl,
    CanonicalRequest,
    ContentPart,
    DocumentPart,
    FileSource,
    ImagePart,
    Message,
    OpaquePart,
    OpenAIParams,
    ReasoningConfig,
    ReasoningPart,
    RefusalPart,
    SamplingConfig,
    TextPart,
    Tool,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
)
from rosetta.ir.response import CanonicalResponse
from rosetta.stop_reasons import from_chat, to_chat

_TRANSLATED_FIELDS = frozenset(
    {
        *OpenAIParams.model_fields,
        "model",
        "messages",
        "tools",
        "tool_choice",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "seed",
        "stop",
        "reasoning_effort",
        "stream",
        "response_format",
        "parallel_tool_calls",
        "safety_identifier",
        "user",
        "prompt_cache_key",
        "metadata",
    }
)


def _parse_content_part(part: dict[str, Any]) -> ContentPart:
    part_type = part.get("type", "text")
    cc = CacheControl.from_wire(part.get("cache_control"))
    if part_type == "text":
        return TextPart(text=part.get("text", ""), cache_control=cc)
    if part_type == "refusal":
        return RefusalPart(text=part.get("refusal", ""), cache_control=cc)
    if part_type == "image_url":
        image = part.get("image_url") or {}
        # Some clients send the URL itself instead of the object.
        fields = image if isinstance(image, dict) else {"url": str(image)}
        return ImagePart(
            source=shared.url_source(fields.get("url", "")),
            detail=fields.get("detail"),
            cache_control=cc,
        )
    file = part.get("file")
    if part_type == "file" and isinstance(file, dict):
        filename = file.get("filename")
        file_data = file.get("file_data")
        return DocumentPart(
            source=shared.file_source(file_data, filename)
            if file_data
            else FileSource(file_id=file.get("file_id", ""), origin="openai_chat"),
            filename=filename,
            cache_control=cc,
        )
    return OpaquePart(block_type=part_type, cache_control=cc)


def _parse_content(content: object) -> list[ContentPart]:
    """Message content: a string or a list of parts."""
    if isinstance(content, str):
        return [TextPart(text=content)]
    if isinstance(content, list):
        return [_parse_content_part(item) for item in content if isinstance(item, dict)]
    return []


def _render_content_part(part: ContentPart, target: RenderTarget) -> dict[str, Any] | None:
    """A message content part; None for empty text and for what a message holds outside `content`."""
    rendered: dict[str, Any] | None
    match part:
        case TextPart():
            rendered = {"type": "text", "text": part.text} if part.text else None
        case ImagePart():
            rendered = _render_image(part) or _omitted(part, target)
        case DocumentPart():
            rendered = _render_document(part) or _omitted(part, target)
        case OpaquePart():
            rendered = _omitted(part, target)
        case ToolCallPart() | ToolResultPart() | ReasoningPart() | RefusalPart():
            return None
        case unreachable:
            assert_never(unreachable)
    return None if rendered is None else _cached(rendered, part.cache_control)


def _omitted(part: ContentPart, target: RenderTarget) -> dict[str, Any]:
    return {"type": "text", "text": shared.omitted(part, target)}


def _render_image(part: ImagePart) -> dict[str, Any] | None:
    url = shared.media_url(part.source)
    if url is None:
        return None
    detail = {} if part.detail is None else {"detail": part.detail}
    return {"type": "image_url", "image_url": {"url": url, **detail}}


def _render_document(part: DocumentPart) -> dict[str, Any] | None:
    if text := shared.titled_text(part):
        return {"type": "text", "text": text}
    match part.source:
        case Base64Source() as source:
            file = {
                "filename": shared.document_filename(part, source.media_type),
                "file_data": shared.data_url(source),
            }
        case FileSource(file_id=file_id, origin=origin) if origin != "anthropic":
            file = {"file_id": file_id}
        case _:
            return None
    return {"type": "file", "file": file}


def parse_request(payload: dict[str, Any]) -> CanonicalRequest:
    messages: list[Message] = []
    system_texts: list[str] = []

    for msg in payload.get("messages", []):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system" or role == "developer":
            if isinstance(content, str):
                system_texts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        system_texts.append(item.get("text", ""))
            continue

        parts: list[ContentPart] = []

        if role in ("tool", "function"):
            call_id = str(msg.get("tool_call_id") or msg.get("function_call_id") or "")
            parts.append(
                ToolResultPart(
                    call_id=call_id,
                    content_parts=_parse_content(content),
                )
            )
            messages.append(Message(role="tool", parts=parts))
            continue

        if role == "assistant":
            parts += _parse_content(content)
            for tc in msg.get("tool_calls") or []:
                func = tc.get("function", {}) or {}
                parts.append(
                    ToolCallPart(
                        call_id=tc.get("id", ""),
                        name=func.get("name", ""),
                        arguments_json_text=func.get("arguments", "") or "{}",
                        cache_control=CacheControl.from_wire(tc.get("cache_control")),
                    )
                )

            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                parts.append(ReasoningPart(visibility="visible", text=str(reasoning)))

            refusal = msg.get("refusal")
            if refusal:
                parts.append(RefusalPart(text=str(refusal)))

            messages.append(Message(role="assistant", parts=parts))
            continue

        # user (default)
        messages.append(Message(role="user", parts=_parse_content(content)))

    tools = [_parse_tool(t) for t in payload.get("tools") or [] if isinstance(t, dict)]

    reasoning = ReasoningConfig()
    effort = payload.get("reasoning_effort")
    if effort in ("low", "medium", "high", "xhigh"):
        reasoning.effort = effort

    stop_raw = payload.get("stop")
    stop_sequences: list[str]
    if isinstance(stop_raw, str):
        stop_sequences = [stop_raw]
    elif isinstance(stop_raw, list):
        stop_sequences = [s for s in stop_raw if isinstance(s, str)]
    else:
        stop_sequences = []

    return CanonicalRequest(
        source_format="openai_chat",
        model=payload.get("model", ""),
        messages=messages,
        system="\n\n".join(system_texts) if system_texts else None,
        tools=tools,
        tool_choice=_parse_tool_choice(payload.get("tool_choice")),
        max_output_tokens=payload.get("max_tokens") or payload.get("max_completion_tokens"),
        sampling=SamplingConfig(
            temperature=payload.get("temperature"),
            top_p=payload.get("top_p"),
            seed=payload.get("seed"),
        ),
        stop_sequences=stop_sequences,
        reasoning=reasoning,
        stream=bool(payload.get("stream", False)),
        response_format=response_format.from_chat(payload.get("response_format")),
        parallel_tool_calls=payload.get("parallel_tool_calls"),
        # `user` is the deprecated name of `safety_identifier`.
        user_id=payload.get("safety_identifier") or payload.get("user"),
        prompt_cache_key=payload.get("prompt_cache_key"),
        metadata=payload.get("metadata") or {},
        openai=OpenAIParams.model_validate(payload),
        untranslated=untranslated(payload, _TRANSLATED_FIELDS),
    )


def _cached(item: dict[str, Any], cache_control: CacheControl | None) -> dict[str, Any]:
    """`item` with its `cache_control` key when the IR item carries a breakpoint."""
    if cache_control is None:
        return item
    return {**item, "cache_control": cache_control.to_wire()}


def _collapsible(parts: list[dict[str, Any]]) -> bool:
    """Whether `parts` can be sent as a plain string: one text part, no breakpoint."""
    return len(parts) == 1 and parts[0]["type"] == "text" and "cache_control" not in parts[0]


def render_request(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any]:
    """Render the IR as a Chat Completions request body.

    Breakpoints the IR carries are written as `cache_control` on system and
    message content parts, tool-message content, `tool_calls` entries and tool
    definitions, the LiteLLM/OpenRouter extension; the pipeline removes them
    for upstreams that have not opted in. Without breakpoints the system prompt
    is one string, as plain Chat servers expect.
    """
    body: dict[str, Any] = {"model": ir.model, "messages": []}

    if isinstance(ir.system, list) and any(p.cache_control for p in ir.system):
        body["messages"].append(
            {
                "role": "system",
                "content": [
                    _cached({"type": "text", "text": p.text}, p.cache_control) for p in ir.system
                ],
            }
        )
    elif ir.system is not None:
        system_text = (
            ir.system if isinstance(ir.system, str) else "\n\n".join(p.text for p in ir.system)
        )
        if system_text:
            body["messages"].append({"role": "system", "content": system_text})

    for msg in ir.messages:
        if msg.role == "system":
            continue

        # Handle tool results: emit each as its own role=tool message first.
        for part in msg.parts:
            if isinstance(part, ToolResultPart):
                body["messages"].append(_render_tool_message(part, target))

        if msg.role == "tool":
            continue

        content_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        reasoning_text = ""
        refusal_text = ""

        for part in msg.parts:
            if (content_part := _render_content_part(part, target)) is not None:
                content_parts.append(content_part)
            elif isinstance(part, ToolCallPart):
                tool_calls.append(
                    _cached(
                        {
                            "id": part.call_id,
                            "type": "function",
                            "function": {
                                "name": part.name,
                                "arguments": part.arguments_json_text or "{}",
                            },
                        },
                        part.cache_control,
                    )
                )
            elif isinstance(part, ReasoningPart):
                if part.text:
                    reasoning_text += part.text
            elif isinstance(part, RefusalPart):
                refusal_text = part.text
            # ToolResultPart already handled above

        if msg.role == "assistant":
            if not (content_parts or tool_calls or reasoning_text or refusal_text):
                continue
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if content_parts:
                if _collapsible(content_parts):
                    assistant_msg["content"] = content_parts[0]["text"]
                else:
                    assistant_msg["content"] = content_parts
            elif not tool_calls:
                assistant_msg["content"] = ""
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            if reasoning_text:
                assistant_msg["reasoning_content"] = reasoning_text
            if refusal_text:
                assistant_msg["refusal"] = refusal_text
            body["messages"].append(assistant_msg)
        elif msg.role == "user":
            if not content_parts:
                continue
            if _collapsible(content_parts):
                body["messages"].append({"role": "user", "content": content_parts[0]["text"]})
            else:
                body["messages"].append({"role": "user", "content": content_parts})

    body.update(_render_tools(ir, target))

    if ir.max_output_tokens:
        body["max_tokens"] = ir.max_output_tokens
    if ir.sampling.temperature is not None:
        body["temperature"] = ir.sampling.temperature
    if ir.sampling.top_p is not None:
        body["top_p"] = ir.sampling.top_p
    if ir.sampling.seed is not None:
        body["seed"] = ir.sampling.seed
    if ir.stop_sequences:
        body["stop"] = ir.stop_sequences if len(ir.stop_sequences) > 1 else ir.stop_sequences[0]
    if ir.reasoning.effort:
        body["reasoning_effort"] = ir.reasoning.effort
    if ir.stream:
        body["stream"] = True
    if ir.response_format is not None:
        body["response_format"] = response_format.to_chat(ir.response_format)
    if (identifier := chat_safety_identifier(ir, target)) is not None:
        body["safety_identifier"] = identifier
    if ir.prompt_cache_key is not None:
        body["prompt_cache_key"] = ir.prompt_cache_key
    if ir.sampling.top_k is not None:
        target.drop("top_k")

    body.update(ir.openai.to_wire())
    # OpenAI answers a 400 to metadata on a Chat request that is not stored.
    if ir.metadata and ir.openai.store:
        body["metadata"] = ir.metadata
    elif ir.metadata:
        target.drop("metadata")
    target.drop(*ir.untranslated)

    # Chat servers send the usage chunk only when asked, and reject the field
    # on a request that does not stream.
    if ir.stream:
        body["stream_options"] = {"include_usage": True}

    return body


def _render_tool_message(part: ToolResultPart, target: RenderTarget) -> dict[str, Any]:
    """One `role=tool` message; content is a text part only when it carries a breakpoint.

    The content is flattened to one text, so a breakpoint on the result itself
    or on any of its parts lands at the end of that text; the result's own wins.
    """
    message: dict[str, Any] = {"role": "tool", "tool_call_id": part.call_id}
    text = shared.result_text(part.content_parts, target)
    inner = [cp.cache_control for cp in part.content_parts if cp.cache_control is not None]
    cache_control = part.cache_control or (inner[-1] if inner else None)
    if cache_control is None:
        message["content"] = text
    else:
        message["content"] = [_cached({"type": "text", "text": text}, cache_control)]
    return message


def _parse_tool(tool: dict[str, Any]) -> Tool:
    cc = CacheControl.from_wire(tool.get("cache_control"))
    tool_type = tool.get("type") or "function"
    fields = tool.get(tool_type) or {}
    if tool_type != "function":
        return Tool(
            name=tool_rules.hosted_name(tool_type, fields.get("name")),
            hosted_type=tool_type,
            cache_control=cc,
        )
    parameters: dict[str, Any] = fields.get("parameters") or {}
    if parameters.get("type") == "object" and "properties" not in parameters:
        parameters = {**parameters, "properties": {}}
    return Tool(
        name=fields.get("name", ""),
        description=fields.get("description") or "",
        input_schema=parameters,
        # Some clients put `strict` beside `function` instead of inside it.
        strict=tool.get("strict", fields.get("strict")),
        cache_control=cc,
    )


def _parse_tool_choice(value: object) -> ToolChoice | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return ToolChoice(mode=tool_rules.mode(value))
    choice_type = str(value.get("type") or "")
    if choice_type == "allowed_tools":
        allowed = value.get("allowed_tools") or {}
        names = (_choice_name(tool) for tool in allowed.get("tools") or [])
        return ToolChoice(mode=tool_rules.mode(allowed.get("mode")), allowed=tuple(names))
    return ToolChoice(mode="tool", name=_choice_name(value))


def _choice_name(entry: dict[str, Any]) -> str:
    """The tool a `{type, <type>: {name}}` reference names."""
    tool_type = str(entry.get("type") or "")
    return tool_rules.hosted_name(tool_type, (entry.get(tool_type) or {}).get("name"))


def _render_tools(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any]:
    tools, choice = tool_rules.selected(ir, target, searches=False)
    if not tools:
        return {}
    body: dict[str, Any] = {"tools": [_render_tool(t) for t in tools]}
    if choice is not None:
        body["tool_choice"] = _render_tool_choice(choice)
    if ir.parallel_tool_calls is not None:
        body["parallel_tool_calls"] = ir.parallel_tool_calls
    return body


def _render_tool(tool: Tool) -> dict[str, Any]:
    function: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.input_schema or {"type": "object", "properties": {}},
    }
    if tool.strict is not None:
        function["strict"] = tool.strict
    return _cached({"type": "function", "function": function}, tool.cache_control)


def _function(name: str | None) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name}}


def _render_tool_choice(choice: ToolChoice) -> str | dict[str, Any]:
    if choice.mode == "tool":
        return _function(choice.name)
    if choice.allowed is None:
        return choice.mode
    allowed = {"mode": choice.mode, "tools": [_function(name) for name in choice.allowed]}
    return {"type": "allowed_tools", "allowed_tools": allowed}


def parse_response(payload: dict[str, Any]) -> CanonicalResponse:
    choices = payload.get("choices") or []
    choice: dict[str, Any] = choices[0] if choices else {}
    msg = choice.get("message", {}) or {}
    parts: list[ContentPart] = []

    content = msg.get("content")
    if isinstance(content, str) and content:
        parts.append(TextPart(text=content))
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                parts.append(_parse_content_part(item))

    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        parts.append(ReasoningPart(visibility="visible", text=str(reasoning)))

    for tc in msg.get("tool_calls") or []:
        func = tc.get("function", {}) or {}
        parts.append(
            ToolCallPart(
                call_id=tc.get("id", ""),
                name=func.get("name", ""),
                arguments_json_text=func.get("arguments", "") or "{}",
            )
        )

    refusal = msg.get("refusal")
    if refusal:
        parts.append(RefusalPart(text=str(refusal)))

    output_messages = [Message(role="assistant", parts=parts)] if parts else []

    finish = choice.get("finish_reason", "") or ""
    usage_data = payload.get("usage")

    return CanonicalResponse(
        id=str(payload.get("id") or ""),
        model=str(payload.get("model") or ""),
        output_messages=output_messages,
        stop=from_chat(finish, has_tool_calls=bool(msg.get("tool_calls"))),
        usage=usage_rules.from_chat(usage_data if isinstance(usage_data, dict) else {}),
    )


def wants_usage(payload: Mapping[str, Any]) -> bool:
    """Whether a streaming Chat request asks for the usage chunk (`stream_options.include_usage`)."""
    options = payload.get("stream_options")
    return isinstance(options, dict) and options.get("include_usage") is True


def render_response(ir: CanonicalResponse) -> dict[str, Any]:
    text_chunks: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    reasoning_text = ""
    refusal_text = ""

    for msg in ir.output_messages:
        for part in msg.parts:
            if isinstance(part, TextPart):
                text_chunks.append(part.text)
            elif isinstance(part, ToolCallPart):
                tool_calls.append(
                    {
                        "id": part.call_id,
                        "type": "function",
                        "function": {
                            "name": part.name,
                            "arguments": part.arguments_json_text or "{}",
                        },
                    }
                )
            elif isinstance(part, ReasoningPart):
                reasoning_text += part.text
            elif isinstance(part, RefusalPart):
                refusal_text = part.text

    message: dict[str, Any] = {"role": "assistant"}
    message["content"] = "".join(text_chunks) if text_chunks else None
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning_text:
        message["reasoning_content"] = reasoning_text
    if refusal_text:
        message["refusal"] = refusal_text

    return {
        "id": ir.id or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": ir.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": to_chat(ir.stop.reason),
            }
        ],
        "usage": usage_rules.to_chat(ir.usage),
    }
