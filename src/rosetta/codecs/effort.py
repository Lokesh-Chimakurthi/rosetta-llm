"""How hard the model should think, between OpenAI's effort levels and Anthropic's thinking.

OpenAI has one scale (`reasoning_effort`, `reasoning.effort`). Anthropic has
`output_config.effort` beside `thinking`, whose type depends on the model:
adaptive on current ones, a token budget on Claude 4.5 and older:
https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, get_args

from rosetta.codecs.target import RenderTarget
from rosetta.config import EffortLevel
from rosetta.ir.request import CanonicalRequest

_SCALE: tuple[EffortLevel, ...] = get_args(EffortLevel.__value__)
# Thinking tokens that stand for each level where a model needs a budget.
_BUDGETS: Mapping[EffortLevel, int] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 12_288,
    "high": 24_576,
    "xhigh": 36_864,
    "max": 49_152,
}
_MIN_BUDGET = 1024
# `max_tokens` covers thinking and answer; the answer keeps at least this many.
_ANSWER_TOKENS = 1024


def level(value: object) -> EffortLevel | None:
    """`value` as a level; None for anything the scale does not have."""
    return next((known for known in _SCALE if known == value), None)


def unknown(field: str, value: object) -> tuple[str, ...]:
    """`field` when its value is set but not a level, to be named as dropped."""
    return (field,) if value is not None and level(value) is None else ()


def from_anthropic(payload: Mapping[str, Any]) -> EffortLevel | None:
    """An explicit effort, else what `thinking` says: `disabled`, or the level nearest its budget."""
    explicit = level((payload.get("output_config") or {}).get("effort"))
    thinking = payload.get("thinking") or {}
    if explicit is not None:
        return explicit
    if thinking.get("type") == "disabled":
        return "none"
    budget = thinking.get("budget_tokens")
    if not isinstance(budget, int):
        return None
    return min(_BUDGETS, key=lambda known: abs(_BUDGETS[known] - budget))


def _nearest(wanted: EffortLevel, levels: Sequence[EffortLevel]) -> EffortLevel:
    """The entry of `levels` closest to `wanted` on the scale, the lower of two as close."""
    at = _SCALE.index(wanted)
    return min(levels, key=lambda known: (abs(_SCALE.index(known) - at), _SCALE.index(known)))


def _field(ir: CanonicalRequest) -> str:
    match ir.source_format:
        case "openai_chat":
            return "reasoning_effort"
        case "openai_responses":
            return "reasoning.effort"
        case _:
            return "thinking" if ir.reasoning.effort == "none" else "output_config.effort"


def for_openai(ir: CanonicalRequest, target: RenderTarget) -> EffortLevel | None:
    """The effort to send to a Chat or Responses provider, or None to leave it at its default."""
    wanted = ir.reasoning.effort
    if wanted is None:
        return None
    levels = target.supports.effort_levels
    if levels is not None and target.supports.thinking:
        return _nearest(wanted, levels)
    # An Anthropic client that turned thinking off did not ask for a level, and
    # models that always reason, or never do, refuse `none`.
    if not target.supports.thinking or (wanted == "none" and ir.source_format == "anthropic"):
        target.drop(_field(ir))
        return None
    return "xhigh" if wanted == "max" else wanted


def for_anthropic(
    ir: CanonicalRequest, target: RenderTarget, *, max_tokens: int, forced_tool: bool
) -> dict[str, Any]:
    """`thinking` and `output_config` for the wanted effort; empty for the model's default."""
    wanted = ir.reasoning.effort
    summary = ir.reasoning.summary is not None
    if wanted is None and not summary:
        return {}
    supports = target.supports
    if not supports.thinking or (wanted is None and not supports.adaptive_thinking):
        if wanted is not None:
            target.drop(_field(ir))
        if summary:
            target.drop("reasoning.summary")
        return {}
    # Current models leave the thinking text out unless asked for it.
    display = {"display": "summarized"} if summary else {}
    if wanted is None:
        return {"thinking": {"type": "adaptive", **display}}
    if supports.effort_levels is not None:
        wanted = _nearest(wanted, supports.effort_levels)
    if wanted == "none":
        return {"thinking": {"type": "disabled"}}
    if supports.adaptive_thinking:
        # Anthropic's scale starts at `low`.
        effort = "low" if wanted == "minimal" else wanted
        return {
            "thinking": {"type": "adaptive", **display},
            "output_config": {"effort": effort},
        }
    budget = min(_BUDGETS[wanted], max_tokens - _ANSWER_TOKENS)
    # A budget and a forced tool call exclude each other.
    if budget < _MIN_BUDGET or forced_tool:
        target.drop(_field(ir))
        return {}
    return {"thinking": {"type": "enabled", "budget_tokens": budget, **display}}
