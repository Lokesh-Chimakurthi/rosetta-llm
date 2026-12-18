"""Canonical stream events — discriminated union for streaming translation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, PrivateAttr

from rosetta.ir.response import Usage
from rosetta.stop_reasons import StopInfo

# The index a parser gives a delta or stop whose part never started (or already
# stopped); no part has it, so `ensure_terminal` drops the event and counts it.
UNSTARTED_PART = -1


class MessageStartEvent(BaseModel):
    type: Literal["message_start"] = "message_start"
    # The upstream's message or response id; renderers mint their own when empty.
    id: str = ""
    model: str = ""
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


type PartType = Literal["text", "refusal", "reasoning", "tool_call"]


class PartStartEvent(BaseModel):
    type: Literal["part_start"] = "part_start"
    index: int = 0
    part_type: PartType = "text"
    call_id: str | None = None
    name: str | None = None
    # A reasoning part whose content is opaque: Anthropic's redacted_thinking,
    # its `data` sent as the part's signature.
    redacted: bool = False
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


class PartDeltaEvent(BaseModel):
    type: Literal["part_delta"] = "part_delta"
    index: int = 0
    delta_type: Literal["text", "refusal", "json", "reasoning", "signature"] = "text"
    text: str = ""
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


class PartStopEvent(BaseModel):
    type: Literal["part_stop"] = "part_stop"
    index: int = 0
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


class MessageDeltaEvent(BaseModel):
    type: Literal["message_delta"] = "message_delta"
    stop: StopInfo | None = None
    usage: Usage | None = None
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


class MessageStopEvent(BaseModel):
    type: Literal["message_stop"] = "message_stop"
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


class PingEvent(BaseModel):
    type: Literal["ping"] = "ping"


class ErrorEvent(BaseModel):
    """A stream that failed; `status` names the failure's kind (`errors.upstream_error_status`),
    and each renderer turns it into its own format's error type."""

    type: Literal["error"] = "error"
    status: int
    message: str = ""
    _raw: dict[str, Any] | None = PrivateAttr(default=None)


CanonicalStreamEvent = (
    MessageStartEvent
    | PartStartEvent
    | PartDeltaEvent
    | PartStopEvent
    | MessageDeltaEvent
    | MessageStopEvent
    | PingEvent
    | ErrorEvent
)
