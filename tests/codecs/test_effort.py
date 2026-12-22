"""Reasoning effort across formats, by what the model supports.

Expected thinking types follow the table at
https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration.
"""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Capabilities, EffortLevel, Format
from tests.support.render import translate

_A: Format = "anthropic"
_C: Format = "openai_chat"
_R: Format = "openai_responses"
_HI = [{"role": "user", "content": "hi"}]


def _anthropic(**fields: Any) -> dict[str, Any]:
    return {"max_tokens": 16, "messages": _HI, **fields}


def _from_chat(
    effort: str, supports: Capabilities, **fields: Any
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, set[str]]:
    """(thinking, output_config, dropped names) of a Chat request sent to Anthropic."""
    request = {"messages": _HI, "max_tokens": 100_000, "reasoning_effort": effort, **fields}
    body, dropped = translate(_C, _A, request, supports=supports)
    return body.get("thinking"), body.get("output_config"), dropped


@pytest.mark.parametrize(
    ("effort", "thinking", "output_config"),
    [
        ("high", {"type": "adaptive"}, {"effort": "high"}),
        ("max", {"type": "adaptive"}, {"effort": "max"}),
        ("minimal", {"type": "adaptive"}, {"effort": "low"}),
        ("none", {"type": "disabled"}, None),
    ],
)
def test_effort_reaches_a_current_claude(
    effort: str, thinking: dict[str, Any], output_config: dict[str, Any] | None
) -> None:
    assert _from_chat(effort, Capabilities()) == (thinking, output_config, set())


@pytest.mark.parametrize(
    ("effort", "max_tokens", "budget"),
    [
        ("minimal", 100_000, 1024),
        ("low", 100_000, 2048),
        ("medium", 100_000, 12_288),
        ("high", 100_000, 24_576),
        ("xhigh", 100_000, 36_864),
        ("max", 100_000, 49_152),
        # The answer keeps 1024 of max_tokens.
        ("high", 8192, 7168),
        ("high", 2048, 1024),
    ],
)
def test_effort_is_a_budget_for_a_claude_without_adaptive_thinking(
    effort: str, max_tokens: int, budget: int
) -> None:
    got = _from_chat(effort, Capabilities(adaptive_thinking=False), max_tokens=max_tokens)
    assert got == ({"type": "enabled", "budget_tokens": budget}, None, set())


@pytest.mark.parametrize(
    "fields",
    [
        # Below Anthropic's minimum budget of 1024 once the answer has its share.
        {"max_tokens": 2047},
        # Anthropic refuses a budget together with a forced tool call.
        {
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "required",
        },
    ],
)
def test_no_budget_is_sent_where_anthropic_would_refuse_it(fields: dict[str, Any]) -> None:
    got = _from_chat("high", Capabilities(adaptive_thinking=False), **fields)
    assert got == (None, None, {"reasoning_effort"})


@pytest.mark.parametrize(
    ("levels", "wanted", "sent"),
    [
        (["low", "medium", "high"], "xhigh", "high"),
        (["low", "medium", "high"], "medium", "medium"),
        # `medium` is as far from `low` as from `high`: the cheaper one.
        (["high", "low"], "medium", "low"),
    ],
)
def test_an_effort_the_model_lacks_is_sent_as_the_nearest(
    levels: list[EffortLevel], wanted: str, sent: str
) -> None:
    supports = Capabilities(effort_levels=levels)
    body, _ = translate(_A, _C, _anthropic(output_config={"effort": wanted}), supports=supports)
    assert body["reasoning_effort"] == sent
    assert _from_chat(wanted, supports)[1] == {"effort": sent}


def test_a_claude_that_cannot_stop_thinking_gets_its_lowest_effort() -> None:
    """Opus 5.6 and others answer `thinking: disabled` with a 400."""
    supports = Capabilities(effort_levels=["low", "medium", "high", "xhigh", "max"])
    assert _from_chat("none", supports) == ({"type": "adaptive"}, {"effort": "low"}, set())


@pytest.mark.parametrize(
    ("fields", "effort", "lost"),
    [
        ({"output_config": {"effort": "low"}, "thinking": {"type": "adaptive"}}, "low", set()),
        ({"output_config": {"effort": "max"}}, "xhigh", set()),
        ({"thinking": {"type": "enabled", "budget_tokens": 10_000}}, "medium", set()),
        # Explicit effort wins over the budget.
        (
            {
                "output_config": {"effort": "low"},
                "thinking": {"type": "enabled", "budget_tokens": 30_000},
            },
            "low",
            set(),
        ),
        ({"thinking": {"type": "adaptive"}}, None, set()),
        # `none` is a 400 on models that always reason, or never do.
        ({"thinking": {"type": "disabled"}}, None, {"thinking"}),
        ({"output_config": {"effort": "extreme"}}, None, {"output_config.effort"}),
    ],
)
@pytest.mark.parametrize("to", [_C, _R])
def test_anthropic_effort_reaches_openai(
    to: Format, fields: dict[str, Any], effort: str | None, lost: set[str]
) -> None:
    body, dropped = translate(_A, to, _anthropic(**fields))
    sent = body.get("reasoning_effort") if to == "openai_chat" else body.get("reasoning")
    expected = {"effort": effort} if to == "openai_responses" and effort else effort
    assert (sent, dropped) == (expected, lost)


def test_thinking_turned_off_reaches_a_model_that_lists_none() -> None:
    supports = Capabilities(effort_levels=["none", "low", "high"])
    body, _ = translate(_A, _C, _anthropic(thinking={"type": "disabled"}), supports=supports)
    assert body["reasoning_effort"] == "none"


def test_an_openai_client_asking_for_none_gets_none() -> None:
    body, _ = translate(_C, _R, {"messages": _HI, "reasoning_effort": "none"})
    assert body["reasoning"] == {"effort": "none"}


@pytest.mark.parametrize(
    ("source", "to", "request_body", "lost"),
    [
        (_C, _A, {"messages": _HI, "reasoning_effort": "low"}, {"reasoning_effort"}),
        (
            _R,
            _C,
            {"input": "hi", "reasoning": {"effort": "low", "summary": "auto"}},
            {"reasoning.effort", "reasoning.summary"},
        ),
        (
            _R,
            _A,
            {"input": "hi", "reasoning": {"summary": "auto"}},
            {"reasoning.summary"},
        ),
    ],
)
def test_a_model_that_does_not_think_is_not_asked_to(
    source: Format, to: Format, request_body: dict[str, Any], lost: set[str]
) -> None:
    body, dropped = translate(source, to, request_body, supports=Capabilities(thinking=False))
    assert not {"thinking", "output_config", "reasoning", "reasoning_effort"} & body.keys()
    assert dropped == lost


@pytest.mark.parametrize(
    ("reasoning", "thinking", "output_config"),
    [
        (
            {"effort": "low", "summary": "auto"},
            {"type": "adaptive", "display": "summarized"},
            {"effort": "low"},
        ),
        ({"summary": "detailed"}, {"type": "adaptive", "display": "summarized"}, None),
    ],
)
def test_a_reasoning_summary_is_asked_of_claude(
    reasoning: dict[str, Any], thinking: dict[str, Any], output_config: dict[str, Any] | None
) -> None:
    """Current Claude models return empty thinking blocks unless `display` asks for text."""
    body, _ = translate(_R, _A, {"input": "hi", "reasoning": reasoning})
    assert (body["thinking"], body.get("output_config")) == (thinking, output_config)
