"""Canonical stream events — discriminated union for streaming translation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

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


class PartDeltaEvent(BaseModel):
    type: Literal["part_delta"] = "part_delta"
    index: int = 0
    delta_type: Literal["text", "refusal", "json", "reasoning", "signature"] = "text"
    text: str = ""


class PartStopEvent(BaseModel):
    type: Literal["part_stop"] = "part_stop"
    index: int = 0


class MessageDeltaEvent(BaseModel):
    type: Literal["message_delta"] = "message_delta"
    stop: StopInfo | None = None
    usage: Usage | None = None


class MessageStopEvent(BaseModel):
    type: Literal["message_stop"] = "message_stop"


class PingEvent(BaseModel):
    type: Literal["ping"] = "ping"


class ErrorEvent(BaseModel):
    """A stream that failed; `status` names the failure's kind (`errors.upstream_error_status`),
    and each renderer turns it into its own format's error type."""

    type: Literal["error"] = "error"
    status: int
    message: str = ""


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
