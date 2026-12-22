"""OpenAI Responses API codec: parse and render to and from canonical IR."""

from __future__ import annotations

import time
import uuid
from typing import Any, assert_never

from rosetta import usage as usage_rules
from rosetta.codecs import content as shared
from rosetta.codecs import effort, limits, reasoning_carrier, response_format, turns
from rosetta.codecs import tools as tool_rules
from rosetta.codecs.request_fields import (
    prompt_cache_key,
    responses_safety_identifier,
    untranslated,
)
from rosetta.codecs.target import RenderTarget
from rosetta.errors import upstream_error_status
from rosetta.ir.errors import UntranslatableRequest, UpstreamFailed
from rosetta.ir.request import (
    Base64Source,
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
    SystemBlock,
    TextPart,
    Tool,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
    UrlSource,
)
from rosetta.ir.response import CanonicalResponse
from rosetta.stop_reasons import from_responses, to_responses

_TRANSLATED_FIELDS = frozenset(
    {
        *OpenAIParams.model_fields,
        "model",
        "input",
        "instructions",
        "tools",
        "tool_choice",
        "max_output_tokens",
        "temperature",
        "top_p",
        "reasoning",
        "text",
        "stream",
        "include",
        "metadata",
        "parallel_tool_calls",
        "safety_identifier",
        "user",
        "prompt_cache_key",
    }
)
# The API refuses a smaller `max_output_tokens`.
_MIN_OUTPUT_TOKENS = 16
_TRANSLATED_NESTED = {"reasoning": ("effort", "summary"), "text": ("format",)}

# Point at conversation state an OpenAI Responses server stores; no other
# format can read it, and translating without it silently loses the
# conversation. parse_request only runs when translating: a request to an
# openai_responses provider passes through without being parsed.
# Field -> error code; the first is the one the Open Responses spec gives:
# https://www.openresponses.org/specification#previous_response_id
_SERVER_STATE = {
    "previous_response_id": "previous_response_not_found",
    "conversation": "conversation_not_supported",
}
_ENCRYPTED_REASONING = "reasoning.encrypted_content"


def _stored_state(subject: str, *, code: str, param: str) -> UntranslatableRequest:
    return UntranslatableRequest(
        f"{subject} refers to conversation state stored by an OpenAI Responses server, "
        "which this model's provider cannot read; send the full conversation in "
        "'input' instead, or use a model whose provider format is openai_responses",
        code=code,
        param=param,
    )


def _parse_reasoning_item(item: dict[str, Any]) -> Message:
    return Message(role="assistant", parts=[reasoning_carrier.decode("openai_responses", item)])


def _parse_content_part(part: dict[str, Any]) -> ContentPart:
    part_type = part.get("type", "")
    if part_type in ("input_text", "output_text", "text"):
        return TextPart(text=part.get("text", ""))
    if part_type == "refusal":
        return RefusalPart(text=part.get("refusal", ""))
    if part_type == "input_image":
        url = part.get("image_url")
        return ImagePart(
            source=shared.url_source(url)
            if url
            else FileSource(file_id=part.get("file_id") or "", origin="openai_responses"),
            detail=part.get("detail"),
        )
    if part_type == "input_file":
        filename = part.get("filename")
        if file_data := part.get("file_data"):
            return DocumentPart(source=shared.file_source(file_data, filename), filename=filename)
        if file_url := part.get("file_url"):
            return DocumentPart(source=shared.url_source(file_url), filename=filename)
        file_id = part.get("file_id") or ""
        return DocumentPart(
            source=FileSource(file_id=file_id, origin="openai_responses"), filename=filename
        )
    return OpaquePart(block_type=part_type)


def _parse_content(content: object) -> list[ContentPart]:
    """Message content or tool output: a string or a list of parts."""
    if isinstance(content, str):
        return [TextPart(text=content)]
    if isinstance(content, list):
        return [_parse_content_part(part) for part in content if isinstance(part, dict)]
    return []


def _parse_input_item(item: dict[str, Any]) -> Message:
    # An `item_reference` may leave out its type, and is then only an id.
    is_reference = {k for k, v in item.items() if v is not None} == {"id"}
    item_type = item.get("type") or ("item_reference" if is_reference else "message")
    if item_type == "message":
        role = item.get("role", "user")
        return Message(
            role="system" if role in ("system", "developer") else role,
            parts=_parse_content(item.get("content")),
        )
    if item_type == "function_call":
        return Message(role="assistant", parts=[_parse_function_call(item)])
    if item_type == "function_call_output":
        result = ToolResultPart(
            call_id=item.get("call_id", ""), content_parts=_parse_content(item.get("output"))
        )
        return Message(role="tool", parts=[result])
    if item_type in ("reasoning", "compaction"):
        return _parse_reasoning_item(item)
    if item_type == "item_reference":
        raise _stored_state(
            "an 'item_reference' input item", code="item_reference_not_supported", param="input"
        )
    # Hosted and custom tool items: `<tool>_call`, and what the client answered it with.
    role = "user" if item_type.endswith("_output") else "assistant"
    return Message(role=role, parts=[OpaquePart(block_type=item_type)])


def _parse_function_call(item: dict[str, Any]) -> ToolCallPart:
    return ToolCallPart(
        call_id=item.get("call_id", ""),
        name=item.get("name", ""),
        arguments_json_text=item.get("arguments", "") or "{}",
    )


def _render_content_part(
    part: ContentPart, role: str, target: RenderTarget
) -> dict[str, Any] | None:
    """A message content part; None for empty text and for what is an item of its own."""
    # Assistant messages hold only output_text and refusal parts.
    assistant = role == "assistant"
    text_type = "output_text" if assistant else "input_text"
    match part:
        case TextPart():
            return {"type": text_type, "text": part.text} if part.text else None
        case RefusalPart():
            return {"type": "refusal", "refusal": part.text} if part.text else None
        case ImagePart():
            rendered = None if assistant else _render_image(part)
        case DocumentPart():
            rendered = None if assistant else _render_document(part)
        case OpaquePart():
            rendered = None
        case ToolCallPart() | ToolResultPart() | ReasoningPart():
            return None
        case unreachable:
            assert_never(unreachable)
    return rendered or {"type": text_type, "text": shared.omitted(part, target)}


def _render_image(part: ImagePart) -> dict[str, Any] | None:
    # Required by the API; "auto" is its default.
    detail = part.detail or "auto"
    if (url := shared.media_url(part.source)) is not None:
        return {"type": "input_image", "image_url": url, "detail": detail}
    return None


def _render_document(part: DocumentPart) -> dict[str, Any] | None:
    if text := shared.titled_text(part):
        return {"type": "input_text", "text": text}
    match part.source:
        case Base64Source() as source:
            return {
                "type": "input_file",
                "filename": shared.document_filename(part, source.media_type),
                "file_data": shared.data_url(source),
            }
        case UrlSource(url=url):
            return {"type": "input_file", "file_url": url}
        case FileSource(file_id=file_id, origin=origin) if origin != "anthropic":
            return {"type": "input_file", "file_id": file_id}
        case _:
            return None


def _render_output(part: ToolResultPart, target: RenderTarget) -> str | list[dict[str, Any]]:
    """`function_call_output.output`: one string, or parts when it holds media."""
    rendered = [
        block
        for inner in part.content_parts
        if (block := _render_content_part(inner, "user", target)) is not None
    ]
    if all(block["type"] == "input_text" for block in rendered):
        return shared.result_text(part.content_parts, target)
    return rendered


def parse_request(payload: dict[str, Any]) -> CanonicalRequest:
    for key, code in _SERVER_STATE.items():
        if payload.get(key) is not None:
            raise _stored_state(f"'{key}'", code=code, param=key)
    messages: list[Message] = []
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        # The API reads a string input as a single user message.
        if raw_input:
            messages.append(Message(role="user", parts=[TextPart(text=raw_input)]))
    else:
        for item in raw_input or []:
            if not isinstance(item, dict):
                continue
            messages.append(_parse_input_item(item))

    tools = [_parse_tool(t) for t in payload.get("tools") or [] if isinstance(t, dict)]

    reasoning = payload.get("reasoning") or {}
    instructions = payload.get("instructions")
    leading = [SystemBlock(text=instructions)] if isinstance(instructions, str) else []
    system, messages = turns.split_system(messages)

    return CanonicalRequest(
        source_format="openai_responses",
        model=payload.get("model", ""),
        messages=messages,
        system=[*leading, *system],
        tools=tools,
        tool_choice=_parse_tool_choice(payload.get("tool_choice")),
        max_output_tokens=payload.get("max_output_tokens"),
        sampling=SamplingConfig(
            temperature=payload.get("temperature"),
            top_p=payload.get("top_p"),
        ),
        reasoning=ReasoningConfig(
            effort=effort.level(reasoning.get("effort")), summary=reasoning.get("summary")
        ),
        stream=bool(payload.get("stream", False)),
        response_format=response_format.from_responses((payload.get("text") or {}).get("format")),
        parallel_tool_calls=payload.get("parallel_tool_calls"),
        # `user` is the deprecated name of `safety_identifier`.
        user_id=payload.get("safety_identifier") or payload.get("user"),
        prompt_cache_key=payload.get("prompt_cache_key"),
        metadata=payload.get("metadata") or {},
        openai=OpenAIParams.model_validate(payload),
        untranslated=(
            *untranslated(payload, _TRANSLATED_FIELDS, _TRANSLATED_NESTED),
            *effort.unknown("reasoning.effort", reasoning.get("effort")),
        ),
    )


def render_request(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any]:
    body: dict[str, Any] = {"model": ir.model, "input": []}

    system, messages = turns.arranged(ir, target)
    if instructions := "\n\n".join(block.text for block in system if block.text):
        body["instructions"] = instructions

    for msg in messages:
        message_content: list[dict[str, Any]] = []

        for part in msg.parts:
            if isinstance(part, ToolCallPart):
                if message_content:
                    body["input"].append(_message_item(msg.role, message_content))
                    message_content = []
                body["input"].append(
                    {
                        "type": "function_call",
                        "call_id": part.call_id,
                        "name": part.name,
                        "arguments": part.arguments_json_text or "{}",
                    }
                )
            elif isinstance(part, ToolResultPart):
                if message_content:
                    body["input"].append(_message_item(msg.role, message_content))
                    message_content = []
                body["input"].append(
                    {
                        "type": "function_call_output",
                        "call_id": part.call_id,
                        "output": _render_output(part, target),
                    }
                )
            elif isinstance(part, ReasoningPart):
                if message_content:
                    body["input"].append(_message_item(msg.role, message_content))
                    message_content = []
                item = reasoning_carrier.for_provider(
                    "openai_responses", part, stored=target.responses_store
                )
                if item is not None:
                    body["input"].append(item)
            elif (content := _render_content_part(part, msg.role, target)) is not None:
                message_content.append(content)

        if message_content:
            body["input"].append(_message_item(msg.role, message_content))

    body.update(_render_tools(ir, target))

    if (max_tokens := limits.max_output_tokens(ir, target)) is not None:
        body["max_output_tokens"] = max(max_tokens, _MIN_OUTPUT_TOKENS)
    body.update(limits.sampling(ir, target, defined=("temperature", "top_p")))

    if (level := effort.for_openai(ir, target)) is not None:
        body["reasoning"] = {"effort": level}
    if ir.stream:
        body["stream"] = True

    if ir.response_format is not None:
        body["text"] = {"format": response_format.to_responses(ir.response_format)}
    if (identifier := responses_safety_identifier(ir)) is not None:
        body["safety_identifier"] = identifier
    if (cache_key := prompt_cache_key(ir, target)) is not None:
        body["prompt_cache_key"] = cache_key
    if ir.metadata:
        body["metadata"] = ir.metadata
    if ir.stop_sequences:
        target.drop("stop" if ir.source_format == "openai_chat" else "stop_sequences")

    body.update(ir.openai.to_wire())
    # Always sent: Responses stores by default, and the other formats do not. A client
    # that refuses storage is never overruled.
    body["store"] = target.responses_store and ir.openai.store is not False
    if ir.openai.store and not body["store"]:
        target.drop("store")
    # Asked for only once the request shows the model reasons; one that does not
    # answers the field with a 400.
    if level not in (None, "none") or any(i["type"] == "reasoning" for i in body["input"]):
        body["include"] = [_ENCRYPTED_REASONING]
    target.drop(*ir.untranslated)

    return body


def _message_item(role: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    # OpenAI's name for system text that is not `instructions`.
    return {
        "type": "message",
        "role": "developer" if role == "system" else role,
        "content": content,
    }


_FUNCTION_FIELDS = ("type", "name", "description", "parameters", "strict")
_WEB_SEARCH_FIELDS = ("type", "filters", "user_location")


def _parse_tool(tool: dict[str, Any]) -> Tool:
    tool_type = tool.get("type") or "function"
    if tool_type == "function":
        return Tool(
            name=tool.get("name", ""),
            description=tool.get("description") or "",
            input_schema=tool.get("parameters") or {},
            strict=tool.get("strict"),
            untranslated=tool_rules.unknown_fields(tool, _FUNCTION_FIELDS),
        )
    return Tool(
        name=tool_rules.hosted_name(tool_type, tool.get("name")),
        hosted_type=tool_type,
        web_search=tool_rules.web_search(tool_type, tool, tool.get("filters") or {}),
        untranslated=tool_rules.unknown_fields(tool, _WEB_SEARCH_FIELDS),
    )


def _parse_tool_choice(value: object) -> ToolChoice | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return ToolChoice(mode=tool_rules.mode(value))
    if value.get("type") == "allowed_tools":
        names = (_choice_name(tool) for tool in value.get("tools") or [])
        return ToolChoice(mode=tool_rules.mode(value.get("mode")), allowed=tuple(names))
    return ToolChoice(mode="tool", name=_choice_name(value))


def _choice_name(entry: dict[str, Any]) -> str:
    """The tool a `{type, name}` or hosted `{type}` reference names."""
    return tool_rules.hosted_name(str(entry.get("type") or ""), entry.get("name"))


def _render_tools(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any]:
    tools, choice = tool_rules.selected(ir, target, searches=True)
    if not tools:
        return {}
    body: dict[str, Any] = {"tools": [_render_tool(t, target) for t in tools]}
    if choice is not None:
        hosted = {t.name for t in tools if t.hosted_type is not None}
        body["tool_choice"] = _render_tool_choice(choice, hosted)
    if ir.parallel_tool_calls is not None:
        body["parallel_tool_calls"] = ir.parallel_tool_calls
    return body


def _render_tool(tool: Tool, target: RenderTarget) -> dict[str, Any]:
    if tool.web_search is not None:
        body: dict[str, Any] = {"type": tool_rules.WEB_SEARCH}
        if tool.web_search.allowed_domains:
            body["filters"] = {"allowed_domains": tool.web_search.allowed_domains}
        if tool.web_search.blocked_domains:
            target.drop("tool_field:blocked_domains")
        if tool.web_search.user_location:
            body["user_location"] = tool.web_search.user_location
        return body
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.input_schema or {"type": "object", "properties": {}},
        # Always sent: Responses enforces the schema when the field is absent,
        # where Chat and Anthropic do not.
        "strict": bool(tool.strict),
    }


def _render_tool_choice(choice: ToolChoice, hosted: set[str]) -> str | dict[str, Any]:
    def reference(name: str | None) -> dict[str, Any]:
        return {"type": name} if name in hosted else {"type": "function", "name": name}

    if choice.mode == "tool":
        return reference(choice.name)
    if choice.allowed is None:
        return choice.mode
    tools = [reference(name) for name in choice.allowed]
    return {"type": "allowed_tools", "mode": choice.mode, "tools": tools}


def parse_response(payload: dict[str, Any]) -> CanonicalResponse:
    output_messages: list[Message] = []
    for item in payload.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type", "")

        if item_type == "message":
            parts: list[ContentPart] = []
            for c in item.get("content", []) or []:
                if not isinstance(c, dict):
                    continue
                ctype = c.get("type", "")
                if ctype == "output_text":
                    parts.append(TextPart(text=c.get("text", "")))
                elif ctype == "refusal":
                    parts.append(RefusalPart(text=c.get("refusal", "")))
            if parts:
                output_messages.append(Message(role="assistant", parts=parts))

        elif item_type == "function_call":
            output_messages.append(Message(role="assistant", parts=[_parse_function_call(item)]))
        elif item_type in ("reasoning", "compaction"):
            output_messages.append(_parse_reasoning_item(item))

    status = payload.get("status", "completed") or "completed"
    incomplete_reason = (payload.get("incomplete_details") or {}).get("reason")
    stop = from_responses(
        status,
        incomplete_reason,
        has_tool_calls=any(isinstance(p, ToolCallPart) for m in output_messages for p in m.parts),
    )
    if stop is None:
        error = payload.get("error")
        fields = error if isinstance(error, dict) else {}
        raise UpstreamFailed(
            str(fields.get("message") or f"upstream response {status}"),
            upstream_error_status(fields.get("code")),
        )

    usage_data = payload.get("usage")

    return CanonicalResponse(
        id=str(payload.get("id") or ""),
        model=str(payload.get("model") or ""),
        output_messages=output_messages,
        stop=stop,
        usage=usage_rules.from_responses(usage_data if isinstance(usage_data, dict) else {}),
    )


def render_response(ir: CanonicalResponse) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    for msg in ir.output_messages:
        text_parts: list[dict[str, Any]] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                text_parts.append({"type": "output_text", "text": part.text, "annotations": []})
            elif isinstance(part, ToolCallPart):
                output.append(
                    {
                        "type": "function_call",
                        "id": f"fc_{uuid.uuid4().hex[:12]}",
                        "call_id": part.call_id,
                        "name": part.name,
                        "arguments": part.arguments_json_text or "{}",
                        "status": "completed",
                    }
                )
            elif isinstance(part, ReasoningPart):
                output.append(reasoning_carrier.for_client("openai_responses", part))
            elif isinstance(part, RefusalPart):
                text_parts.append({"type": "refusal", "refusal": part.text})

        if text_parts:
            output.append(
                {
                    "type": "message",
                    "id": f"msg_{uuid.uuid4().hex[:12]}",
                    "status": "completed",
                    "role": "assistant",
                    "content": text_parts,
                }
            )

    status, incomplete_reason = to_responses(ir.stop.reason)

    return {
        "id": ir.id or f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "model": ir.model,
        "status": status,
        **({"incomplete_details": {"reason": incomplete_reason}} if incomplete_reason else {}),
        "output": output,
        "usage": usage_rules.to_responses(ir.usage),
    }
