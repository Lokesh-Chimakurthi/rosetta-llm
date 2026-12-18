"""Why a response ended: the one mapping between each format's vocabulary and the IR's.

Stream and non-stream codecs both call these functions, so a stop reason
reads the same whichever way it travels. References: Anthropic's
`stop_reason` enum (https://platform.claude.com/docs/en/api/http/beta/messages/create),
Chat's `finish_reason`, and the Responses status and `incomplete_details`
(https://www.openresponses.org/specification#state-machines).
"""

from __future__ import annotations

from enum import StrEnum
from typing import assert_never

from pydantic import BaseModel


class StopReason(StrEnum):
    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    TOOL_USE = "tool_use"
    PAUSE_TURN = "pause_turn"
    REFUSAL = "refusal"
    COMPACTION = "compaction"
    MODEL_CONTEXT_WINDOW_EXCEEDED = "model_context_window_exceeded"


class StopInfo(BaseModel):
    """Why the response ended: the IR reason, and the value the upstream sent.

    `unrecognized`: `raw` is not in this module's vocabulary, so `reason` is a
    default; the pipeline logs such a value at any level.
    """

    reason: StopReason
    raw: str = ""
    stop_sequence: str | None = None
    unrecognized: bool = False


_BY_VALUE = {r.value: r for r in StopReason}

_FROM_CHAT = {
    "length": StopReason.MAX_TOKENS,
    "tool_calls": StopReason.TOOL_USE,
    "function_call": StopReason.TOOL_USE,
    "content_filter": StopReason.REFUSAL,
}


def from_anthropic(raw: str | None, *, stop_sequence: str | None = None) -> StopInfo:
    """Anthropic's `stop_reason`; an unknown value is end_turn."""
    reason = _BY_VALUE.get(raw or "")
    return StopInfo(
        reason=reason or StopReason.END_TURN,
        raw=raw or "",
        stop_sequence=stop_sequence,
        unrecognized=reason is None and bool(raw),
    )


def from_chat(finish_reason: str | None, *, has_tool_calls: bool) -> StopInfo:
    """Chat's `finish_reason`.

    `stop` and an unknown value mean tool_use when the reply holds tool calls
    (some servers finish a tool-calling reply with `stop`), else end_turn.
    An Anthropic stop reason in its place, as LiteLLM relays from Bedrock
    (`max_tokens`), keeps its meaning.
    """
    raw = finish_reason or ""
    if raw in _FROM_CHAT:
        return StopInfo(reason=_FROM_CHAT[raw], raw=raw)
    if raw != "stop" and (reason := _BY_VALUE.get(raw)) is not None:
        return StopInfo(reason=reason, raw=raw)
    default = StopReason.TOOL_USE if has_tool_calls else StopReason.END_TURN
    return StopInfo(reason=default, raw=raw, unrecognized=raw not in ("", "stop"))


def from_responses(
    status: str, incomplete_reason: str | None, *, has_tool_calls: bool
) -> StopInfo | None:
    """A Responses `status` and `incomplete_details.reason`; `raw` is the reason when given.

    None means the response failed or was cancelled: the caller reports an
    error instead of a stop reason.
    """
    if status in ("failed", "cancelled"):
        return None
    if status == "incomplete":
        reason = (
            StopReason.REFUSAL if incomplete_reason == "content_filter" else StopReason.MAX_TOKENS
        )
        return StopInfo(
            reason=reason,
            raw=incomplete_reason or status,
            unrecognized=incomplete_reason
            not in (None, "", "content_filter", "max_output_tokens"),
        )
    default = StopReason.TOOL_USE if has_tool_calls else StopReason.END_TURN
    return StopInfo(reason=default, raw=status, unrecognized=status != "completed")


def to_anthropic(reason: StopReason) -> str:
    return reason.value


def to_chat(reason: StopReason) -> str:
    match reason:
        case (
            StopReason.END_TURN
            | StopReason.STOP_SEQUENCE
            | StopReason.PAUSE_TURN
            | StopReason.COMPACTION
        ):
            return "stop"
        case StopReason.MAX_TOKENS | StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED:
            return "length"
        case StopReason.TOOL_USE:
            return "tool_calls"
        case StopReason.REFUSAL:
            return "content_filter"
        case _:
            assert_never(reason)


def to_responses(reason: StopReason) -> tuple[str, str | None]:
    """The Responses `status` and `incomplete_details.reason` (None when complete).

    A refusal is a content filter's cut, Responses' `incomplete` with
    `content_filter`: the inverse of `from_responses`.
    """
    match reason:
        case StopReason.MAX_TOKENS | StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED:
            return "incomplete", "max_output_tokens"
        case StopReason.REFUSAL:
            return "incomplete", "content_filter"
        case (
            StopReason.END_TURN
            | StopReason.STOP_SEQUENCE
            | StopReason.PAUSE_TURN
            | StopReason.COMPACTION
            | StopReason.TOOL_USE
        ):
            return "completed", None
        case _:
            assert_never(reason)
