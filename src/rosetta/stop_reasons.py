"""Why a response ended: the one mapping between each format's vocabulary and the IR's.

Stream and non-stream codecs both call these functions, so a stop reason
reads the same whichever way it travels. References: Anthropic's
`stop_reason` enum (https://platform.claude.com/docs/en/api/http/beta/messages/create),
Chat's `finish_reason`, and the Responses status and `incomplete_details`
(https://www.openresponses.org/specification#state-machines).
"""

from __future__ import annotations

from enum import StrEnum

from rosetta.observability import request_log


class StopReason(StrEnum):
    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    TOOL_USE = "tool_use"
    PAUSE_TURN = "pause_turn"
    REFUSAL = "refusal"
    COMPACTION = "compaction"
    MODEL_CONTEXT_WINDOW_EXCEEDED = "model_context_window_exceeded"


_BY_VALUE = {r.value: r for r in StopReason}

_FROM_CHAT = {
    "length": StopReason.MAX_TOKENS,
    "tool_calls": StopReason.TOOL_USE,
    "function_call": StopReason.TOOL_USE,
    "content_filter": StopReason.REFUSAL,
}


def _unrecognized(raw: str | None) -> None:
    # Visible at any log level, so an upstream's new vocabulary is noticed.
    if raw:
        request_log().upstream_stop_reason = raw


def from_anthropic(raw: str | None) -> StopReason:
    """Anthropic's `stop_reason`; an unknown value is end_turn."""
    reason = _BY_VALUE.get(raw or "")
    if reason is None:
        _unrecognized(raw)
        return StopReason.END_TURN
    return reason


def from_chat(finish_reason: str | None, *, has_tool_calls: bool) -> StopReason:
    """Chat's `finish_reason`.

    `stop` and an unknown value mean tool_use when the reply holds tool calls
    (some servers finish a tool-calling reply with `stop`), else end_turn.
    An Anthropic stop reason in its place, as LiteLLM relays from Bedrock
    (`max_tokens`), keeps its meaning.
    """
    if finish_reason in _FROM_CHAT:
        return _FROM_CHAT[finish_reason]
    if finish_reason != "stop" and (reason := _BY_VALUE.get(finish_reason or "")) is not None:
        return reason
    if finish_reason != "stop":
        _unrecognized(finish_reason)
    return StopReason.TOOL_USE if has_tool_calls else StopReason.END_TURN


def from_responses(
    status: str, incomplete_reason: str | None, *, has_tool_calls: bool
) -> StopReason | None:
    """A Responses `status` and `incomplete_details.reason`.

    None means the response failed or was cancelled: the caller reports an
    error instead of a stop reason.
    """
    if status in ("failed", "cancelled"):
        return None
    if status == "incomplete":
        if incomplete_reason == "content_filter":
            return StopReason.REFUSAL
        if incomplete_reason != "max_output_tokens":
            _unrecognized(incomplete_reason)
        return StopReason.MAX_TOKENS
    if status != "completed":
        _unrecognized(status)
    return StopReason.TOOL_USE if has_tool_calls else StopReason.END_TURN


def to_anthropic(reason: StopReason) -> str:
    return reason.value


_TO_CHAT = {
    StopReason.END_TURN: "stop",
    StopReason.STOP_SEQUENCE: "stop",
    StopReason.PAUSE_TURN: "stop",
    StopReason.COMPACTION: "stop",
    StopReason.MAX_TOKENS: "length",
    StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED: "length",
    StopReason.TOOL_USE: "tool_calls",
    StopReason.REFUSAL: "content_filter",
}


def to_chat(reason: StopReason) -> str:
    return _TO_CHAT[reason]


def to_responses(reason: StopReason) -> tuple[str, str | None]:
    """The Responses `status` and `incomplete_details.reason` (None when complete)."""
    if reason in (StopReason.MAX_TOKENS, StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED):
        return "incomplete", "max_output_tokens"
    return "completed", None
