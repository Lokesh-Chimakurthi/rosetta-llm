"""Output limit and sampling parameters in another format.

Claude's sampling rules:
https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration#sampling-parameters
"""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Capabilities, Format
from tests.support.render import translate

_A: Format = "anthropic"
_C: Format = "openai_chat"
_R: Format = "openai_responses"
_HI = [{"role": "user", "content": "hi"}]
_SAMPLING = ("temperature", "top_p", "top_k", "seed")


@pytest.mark.parametrize(
    ("to", "field", "asked", "model_max", "sent"),
    [
        (_C, "max_tokens", 100, 99, 99),
        (_C, "max_tokens", 100, 100, 100),
        (_C, "max_tokens", 100, None, 100),
        (_R, "max_output_tokens", 100, 99, 99),
        # Responses refuses less than 16.
        (_R, "max_output_tokens", 15, None, 16),
        (_R, "max_output_tokens", 17, None, 17),
    ],
)
def test_output_limit(
    to: Format, field: str, asked: int, model_max: int | None, sent: int
) -> None:
    body, _ = translate(
        _A, to, {"max_tokens": asked, "messages": _HI}, max_output_tokens=model_max
    )
    assert body[field] == sent


@pytest.mark.parametrize("to", [_C, _R])
def test_no_output_limit_is_invented_for_openai(to: Format) -> None:
    source = _R if to == "openai_chat" else _C
    request: dict[str, Any] = (
        {"input": "hi"} if source == "openai_responses" else {"messages": _HI}
    )
    body, _ = translate(source, to, request, max_output_tokens=99)
    assert not {"max_tokens", "max_output_tokens"} & body.keys()


@pytest.mark.parametrize(
    ("asked", "sent", "lost"),
    [
        ({"temperature": 1.4}, {"temperature": 1}, set()),
        ({"temperature": 0.4}, {"temperature": 0.4}, set()),
        ({"top_p": 0.4}, {"top_p": 0.4}, set()),
        # Together they are a 400.
        ({"temperature": 0.4, "top_p": 0.4}, {"temperature": 0.4}, {"top_p"}),
        # Thinking allows temperature 1 and a top_p from 0.95.
        ({"temperature": 0.9, "reasoning_effort": "low"}, {}, {"temperature"}),
        ({"temperature": 1, "reasoning_effort": "low"}, {"temperature": 1}, set()),
        ({"top_p": 0.94, "reasoning_effort": "low"}, {}, {"top_p"}),
        ({"top_p": 0.95, "reasoning_effort": "low"}, {"top_p": 0.95}, set()),
        (
            {"temperature": 0.9, "top_p": 0.95, "reasoning_effort": "low"},
            {"top_p": 0.95},
            {"temperature"},
        ),
        ({"temperature": 0.9, "reasoning_effort": "none"}, {"temperature": 0.9}, set()),
    ],
)
def test_sampling_for_claude(asked: dict[str, Any], sent: dict[str, Any], lost: set[str]) -> None:
    body, dropped = translate(_C, _A, {"messages": _HI, **asked})
    assert {k: v for k, v in body.items() if k in _SAMPLING} == sent
    assert dropped == lost


def test_openai_takes_a_temperature_above_one() -> None:
    body, _ = translate(_C, _R, {"messages": _HI, "temperature": 1.4})
    assert body["temperature"] == 1.4


@pytest.mark.parametrize("to", [_A, _R])
def test_a_sampling_parameter_the_model_refuses_is_dropped(to: Format) -> None:
    body, dropped = translate(
        _C,
        to,
        {"messages": _HI, "temperature": 0.5, "top_p": 0.5},
        supports=Capabilities(sampling_params=["top_p"]),
    )
    assert {k: v for k, v in body.items() if k in _SAMPLING} == {"top_p": 0.5}
    assert dropped == {"temperature"}
