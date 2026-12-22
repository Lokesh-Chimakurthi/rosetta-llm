"""The order of a conversation's messages, as each target accepts it.

System text may come at the start (`CanonicalRequest.system`) or later, as a
`role: "system"` message whose position carries meaning: it applies from there on.
"""

from __future__ import annotations

from collections.abc import Sequence

from rosetta.codecs.target import RenderTarget
from rosetta.ir.request import (
    CanonicalRequest,
    Message,
    SystemBlock,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)


def _blocks(message: Message) -> list[SystemBlock]:
    return [
        SystemBlock(text=part.text, cache_control=part.cache_control)
        for part in message.parts
        if isinstance(part, TextPart)
    ]


def split_system(messages: Sequence[Message]) -> tuple[list[SystemBlock], list[Message]]:
    """The system messages the conversation opens with, as blocks, and the rest of it."""
    start = next((i for i, m in enumerate(messages) if m.role != "system"), len(messages))
    return [block for m in messages[:start] for block in _blocks(m)], list(messages[start:])


def as_text(system: Sequence[SystemBlock]) -> list[TextPart]:
    return [TextPart(text=block.text, cache_control=block.cache_control) for block in system]


def arranged(
    ir: CanonicalRequest, target: RenderTarget
) -> tuple[list[SystemBlock], list[Message]]:
    """The system blocks and messages to render.

    For a model that takes system text only at the start
    (`supports.mid_conversation_system = false`), later system messages move
    there: they lose their position, but not their authority.
    """
    if target.supports.mid_conversation_system:
        return ir.system, ir.messages
    late = [block for m in ir.messages if m.role == "system" for block in _blocks(m)]
    return [*ir.system, *late], [m for m in ir.messages if m.role != "system"]


def coalesced(messages: Sequence[Message]) -> list[Message]:
    """`messages` with each assistant turn whole, for Chat and Anthropic.

    Responses splits a turn into items, one per tool call. Both other APIs
    want a turn's calls in one message and its results right after it, so
    adjacent assistant messages are joined, and a system message between a
    call and its result moves behind the results.
    """
    turns: list[Message] = []
    held: list[Message] = []
    unanswered: set[str] = set()
    for message in messages:
        if message.role == "system":
            (held if unanswered else turns).append(message)
            continue
        if message.role == "assistant":
            unanswered |= {p.call_id for p in message.parts if isinstance(p, ToolCallPart)}
            if turns and turns[-1].role == "assistant":
                parts = [*turns[-1].parts, *message.parts]
                turns[-1] = turns[-1].model_copy(update={"parts": parts})
            else:
                turns.append(message)
            continue
        answered = {p.call_id for p in message.parts if isinstance(p, ToolResultPart)}
        unanswered = unanswered - answered if answered else set()
        if not answered:
            turns += held
            held = []
        turns.append(message)
        if not unanswered:
            turns += held
            held = []
    return [*turns, *held]
