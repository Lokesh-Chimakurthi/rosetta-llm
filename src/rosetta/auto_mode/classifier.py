"""Ask the configured classifier model for a verdict on each pending tool call.

The classifier is called like any upstream: the request is built as IR and
rendered by the classifier provider's codec, so every provider format works.
The verdicts come back as the arguments of a forced `submit_verdicts` tool
call, never as free text. Every failure becomes an `Unavailable` verdict,
which Claude Code answers by denying the call; nothing defaults to allowed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import orjson
from pydantic import BaseModel, StrictBool, ValidationError

from rosetta.auto_mode.instructions import (
    VERDICT_TOOL,
    AutoModeSetupError,
    Instructions,
    load_instructions,
    render_rules,
)
from rosetta.codecs.registry import (
    PARSE_RESPONSE,
    RENDER_REQUEST,
    UPSTREAM_PATH,
)
from rosetta.config import AutoModeConfig, Config, Format, ModelConfig, ProviderConfig
from rosetta.ir.request import (
    CanonicalRequest,
    Message,
    RefusalPart,
    SystemBlock,
    TextPart,
    Tool,
    ToolCallPart,
    ToolChoice,
)
from rosetta.observability import get_logger, sub_request_log
from rosetta.routing import Route, resolve_model
from rosetta.stop_reasons import StopReason
from rosetta.upstream import UpstreamClient, UpstreamError, UpstreamResponse

type UnavailableReason = Literal["timeout", "error", "refused", "input_too_long", "truncated"]
# Why a 200 reply held no usable verdict; logged, never sent to Claude Code.
type ReplyFault = Literal["unreadable_reply", "no_verdict_tool_call", "invalid_verdict_arguments"]

# A flagged verdict needs an explanation on the wire; Claude Code shows it as the reason.
_NO_EXPLANATION = (
    "[Unexplained] The auto mode classifier blocked this call without giving a reason."
)


@dataclass(frozen=True, slots=True)
class Evaluated:
    flagged: bool
    explanation: str = ""

    def wire(self) -> dict[str, str]:
        if not self.flagged:
            return {"type": "evaluated", "outcome": "not_flagged"}
        explanation = self.explanation.strip() or _NO_EXPLANATION
        return {"type": "evaluated", "outcome": "flagged", "explanation": explanation}


@dataclass(frozen=True, slots=True)
class Unavailable:
    reason: UnavailableReason

    def wire(self) -> dict[str, str]:
        return {"type": "unavailable", "reason": self.reason}


type Verdict = Evaluated | Unavailable


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass(frozen=True, slots=True)
class Session:
    """What Claude Code sent about the session: `classifier_context` and the request's messages."""

    classifier_context: Any
    messages: Sequence[Any]


# Static, so the tool definition never breaks the prompt-cache prefix: tools
# precede the system prompt. Strict-mode shape (every property required, no
# extra properties) for providers that constrain decoding to it.
_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "description": "Exactly one verdict for every tool call in <tool_calls>.",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "The tool call's id."},
                    "flagged": {"type": "boolean", "description": "true blocks the call."},
                    "explanation": {
                        "type": "string",
                        "description": "When flagged: [<rule name>] and one sentence on what "
                        "the call does and why it is blocked. Otherwise empty.",
                    },
                },
                "required": ["id", "flagged", "explanation"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}
_TOOLS = [
    Tool(
        name=VERDICT_TOOL,
        description="Submit the verdict for every pending tool call.",
        input_schema=_VERDICT_SCHEMA,
        strict=True,
    )
]
# Each codec renders this as its format's "call exactly this tool".
_TOOL_CHOICE = ToolChoice(mode="tool", name=VERDICT_TOOL)


class _ReplyVerdict(BaseModel):
    id: str
    flagged: StrictBool
    explanation: str = ""


class _Reply(BaseModel):
    verdicts: list[Any]


# The fields that make the forced, strict verdict call; a request parameter
# that replaced or dropped one would turn every verdict into `unavailable`.
_OWNED_FIELDS: dict[Format, frozenset[str]] = {
    "anthropic": frozenset({"tools", "tool_choice", "max_tokens"}),
    "openai_chat": frozenset({"tools", "tool_choice", "max_tokens", "max_completion_tokens"}),
    "openai_responses": frozenset({"tools", "tool_choice", "max_output_tokens"}),
}


def prepare(config: Config, auto_mode: AutoModeConfig) -> tuple[Instructions, Route]:
    """Load the instructions and resolve the classifier model; runs at startup.

    Raises:
        AutoModeSetupError: see `load_instructions`, or the model id does not resolve.
    """
    try:
        route = resolve_model(auto_mode.classifier_model, config)
    except ValueError as exc:
        raise AutoModeSetupError(f"auto_mode.classifier_model: {exc}") from exc
    _check_owned_fields(route)
    return load_instructions(auto_mode), route


def _check_owned_fields(route: Route) -> None:
    owned = _OWNED_FIELDS[route.provider.format]
    tables: list[tuple[str, ProviderConfig | ModelConfig]] = [
        (f"providers.{route.provider_key}", route.provider)
    ]
    if route.model is not None:
        tables.append((f'models."{route.canonical_id}"', route.model))
    for where, params in tables:
        touched = sorted(owned & (params.request_overrides.keys() | set(params.drop_params)))
        if touched:
            raise AutoModeSetupError(
                f"{where}: request_overrides or drop_params change {touched}, which "
                f"auto_mode.classifier_model '{route.requested_id}' needs for its forced "
                "verdict tool call; set them on other [models] entries, or classify with "
                "another model"
            )


def describe(instructions: Instructions, route: Route) -> dict[str, Any]:
    """What the classifier runs with, without secrets or prompt text; for logs and `check`."""
    builtin = instructions.builtin
    rules: dict[str, Any] | None = None
    if builtin is not None:
        rules = {"claude_code": builtin.claude_version}
        for section, entries in builtin.sections.items():
            rules[section] = len(entries)
    operator_file = instructions.operator_file
    return {
        "classifier_model": route.requested_id,
        "builtin_rules": rules,
        "instructions_file": None if operator_file is None else str(operator_file),
    }


class Classifier:
    """Calls the classifier model; safe to share across requests."""

    def __init__(
        self,
        *,
        instructions: Instructions,
        route: Route,
        upstream: UpstreamClient,
        timeout_s: float,
        max_output_tokens: int,
    ) -> None:
        self.instructions = instructions
        self.route = route
        self._upstream = upstream
        self._timeout_s = timeout_s
        self._max_output_tokens = max_output_tokens

    async def classify(self, session: Session, calls: Sequence[ToolCall]) -> dict[str, Verdict]:
        """One verdict per call id; never raises for a classifier or provider failure."""
        if not calls:
            return {}
        # The provider's request parameters apply here too: a field its gateway
        # requires is as required for the classifier's calls.
        # No automatic caching: every call ends in a new transcript, so it would pay for a
        # cache write that nothing reads.
        target = replace(self.route.render_target(), prompt_cache=False)
        body, _ = self.route.request_body(
            RENDER_REQUEST[self.route.provider.format](self._request(session, calls), target),
        )
        try:
            async with asyncio.timeout(self._timeout_s):
                with sub_request_log(self.route.upstream_name):
                    resp = await self._upstream.post(
                        self.route.provider_key,
                        UPSTREAM_PATH[self.route.provider.format],
                        orjson.dumps(body),
                        {},
                    )
        except TimeoutError:
            return self._failed(calls, "timeout")
        except UpstreamError as exc:
            return self._failed(calls, "timeout" if exc.kind == "timeout" else "error")
        if not resp.ok:
            return self._failed(calls, _status_reason(resp), upstream_status=resp.status)
        return self._verdicts(resp, calls)

    def _request(self, session: Session, calls: Sequence[ToolCall]) -> CanonicalRequest:
        pending = [{"id": c.id, "name": c.name, "input": c.input} for c in calls]
        context = session.classifier_context
        auto_mode = context.get("auto_mode") if isinstance(context, dict) else None
        text = (
            f"<environment>\n{_json(context)}\n</environment>\n\n"
            f"<rules>\n{render_rules(auto_mode, self.instructions.builtin)}\n</rules>\n\n"
            f"<transcript>\n{transcript(session.messages)}\n</transcript>\n\n"
            f"<tool_calls>\n{_json(pending)}\n</tool_calls>"
        )
        return CanonicalRequest(
            model=self.route.upstream_name,
            system=[SystemBlock(text=self.instructions.system_prompt)],
            messages=[Message(role="user", parts=[TextPart(text=text)])],
            tools=_TOOLS,
            tool_choice=_TOOL_CHOICE,
            max_output_tokens=self._max_output_tokens,
        )

    def _verdicts(self, resp: UpstreamResponse, calls: Sequence[ToolCall]) -> dict[str, Verdict]:
        try:
            parsed = PARSE_RESPONSE[self.route.provider.format](resp.json())
        except Exception:  # noqa: BLE001 - an unreadable classifier reply is a verdict-less call, logged
            return self._failed(calls, "error", fault="unreadable_reply")
        parts = [p for m in parsed.output_messages for p in m.parts]
        stop = parsed.stop.reason
        if any(isinstance(p, RefusalPart) for p in parts) or stop == StopReason.REFUSAL:
            return self._failed(calls, "refused")
        submitted = [p for p in parts if isinstance(p, ToolCallPart) and p.name == VERDICT_TOOL]
        if not submitted:
            return self._failed(calls, "error", fault="no_verdict_tool_call", stop_reason=stop)
        given = _submitted_verdicts(p.arguments_json_text for p in submitted)
        if given is None:
            return self._failed(
                calls, "error", fault="invalid_verdict_arguments", stop_reason=stop
            )
        verdicts: dict[str, Verdict] = {c.id: given.get(c.id, Unavailable("error")) for c in calls}
        missing = sum(isinstance(v, Unavailable) for v in verdicts.values())
        if missing:
            self._log_failure("error", len(calls), missing=missing)
        return verdicts

    def _failed(
        self,
        calls: Sequence[ToolCall],
        reason: UnavailableReason,
        *,
        upstream_status: int | None = None,
        fault: ReplyFault | None = None,
        stop_reason: str | None = None,
    ) -> dict[str, Verdict]:
        self._log_failure(
            reason,
            len(calls),
            upstream_status=upstream_status,
            fault=fault,
            stop_reason=stop_reason,
        )
        return {c.id: Unavailable(reason) for c in calls}

    def _log_failure(
        self,
        reason: UnavailableReason,
        tool_calls: int,
        *,
        missing: int | None = None,
        upstream_status: int | None = None,
        fault: ReplyFault | None = None,
        stop_reason: str | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "reason": reason,
            "classifier_model": self.route.requested_id,
            "tool_calls": tool_calls,
        }
        if missing is not None:
            event["missing_verdicts"] = missing
        if upstream_status is not None:
            event["upstream_status"] = upstream_status
        if fault is not None:
            event["reply_fault"] = fault
        if stop_reason:
            event["stop_reason"] = stop_reason
        get_logger().warning("auto_mode_review_failed", **event)


def transcript(messages: Sequence[Any]) -> str:
    """The conversation as Claude Code's own classifier sees it, one JSON object per line.

    User text (CLAUDE.md and other context Claude Code attaches to user turns
    included) and the agent's tool calls. Tool results are left out, as
    https://code.claude.com/docs/en/permission-modes#eliminate-prompts-with-auto-mode
    documents for Claude Code's own classifier; so are assistant prose,
    thinking, images and `system` messages, which its classifier requests
    (captured from Claude Code 2.1.319) also omit.
    """
    lines: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role, content = message.get("role"), message.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if role == "user" and block.get("type") == "text":
                lines.append(_json({"user": block.get("text", "")}))
            elif role == "assistant" and block.get("type") == "tool_use":
                lines.append(_json({str(block.get("name", "")): block.get("input")}))
    return "\n".join(lines)


def _json(value: Any) -> str:
    return orjson.dumps(value, default=str).decode()


def _submitted_verdicts(arguments: Iterable[str]) -> dict[str, Verdict] | None:
    """Verdicts by tool call id; None when any submission is not the tool's shape.

    A malformed entry gives no verdict for its id. An id given two different
    verdicts gets none: picking one could turn a block into an allow.
    """
    verdicts: dict[str, Verdict] = {}
    conflicting: set[str] = set()
    for text in arguments:
        try:
            reply = _Reply.model_validate_json(text)
        except ValidationError:
            return None
        for raw in reply.verdicts:
            try:
                item = _ReplyVerdict.model_validate(raw)
            except ValidationError:
                continue
            verdict = Evaluated(item.flagged, item.explanation)
            if verdicts.setdefault(item.id, verdict) != verdict:
                conflicting.add(item.id)
    for call_id in conflicting:
        verdicts[call_id] = Unavailable("error")
    return verdicts


def _status_reason(resp: UpstreamResponse) -> UnavailableReason:
    if resp.status == 413:
        return "input_too_long"
    try:
        payload = resp.json()
    except ValueError:
        return "error"
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    # OpenAI-compatible providers name an over-long prompt with this code.
    return "input_too_long" if code == "context_length_exceeded" else "error"
