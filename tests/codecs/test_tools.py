"""Tool definitions and tool choice in another format."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Format
from rosetta.ir.errors import UntranslatableRequest
from tests.support.render import translate

_A: Format = "anthropic"
_C: Format = "openai_chat"
_R: Format = "openai_responses"

_PARAMS = {"type": "object", "properties": {"q": {"type": "string"}}}
_USER: dict[Format, dict[str, Any]] = {
    _A: {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    _C: {"messages": [{"role": "user", "content": "hi"}]},
    _R: {"input": "hi"},
}


def _function(fmt: Format, name: str = "f", **fields: Any) -> dict[str, Any]:
    if fmt == "anthropic":
        return {"name": name, "description": "d", "input_schema": _PARAMS, **fields}
    function = {"name": name, "description": "d", "parameters": _PARAMS, **fields}
    if fmt == "openai_chat":
        return {"type": "function", "function": function}
    return {"type": "function", **function}


_CLOSED = {**_PARAMS, "required": ["q"], "additionalProperties": False}


@pytest.mark.parametrize(
    ("schema", "strict"),
    [
        (_CLOSED, True),
        ({**_CLOSED, "required": []}, None),
        ({**_CLOSED, "additionalProperties": True}, None),
        # The rule holds at every depth.
        (
            {
                "type": "object",
                "properties": {"rows": {"type": "array", "items": _PARAMS}},
                "required": ["rows"],
                "additionalProperties": False,
            },
            None,
        ),
    ],
)
def test_strict_from_anthropic_reaches_openai_only_with_a_schema_it_accepts(
    schema: dict[str, Any], strict: bool | None
) -> None:
    tool = {"name": "f", "input_schema": schema, "strict": True}
    [sent], _, dropped = _send(_A, _C, [tool])
    assert sent["function"].get("strict") is strict
    assert dropped == (set() if strict else {"tool_field:strict"})


def _send(
    source: Format, to: Format, tools: list[dict[str, Any]], choice: Any = None
) -> tuple[Any, Any, set[str]]:
    """(tools, tool_choice, dropped names) of the translated request."""
    request = {**_USER[source], "tools": tools}
    if choice is not None:
        request["tool_choice"] = choice
    body, dropped = translate(source, to, request)
    return body.get("tools"), body.get("tool_choice"), dropped


@pytest.mark.parametrize(
    ("source", "to", "tool", "expected", "lost"),
    [
        # Exactly these keys: none of Chat's own (`type`, `function`) may come along.
        (_C, _A, _function(_C, strict=True), _function(_A, strict=True), set()),
        (_C, _A, _function(_C, strict=False), _function(_A), set()),
        (_A, _C, _function(_A), _function(_C), set()),
        # Responses enforces the schema unless told otherwise; Chat and Anthropic do not.
        (_A, _R, _function(_A), _function(_R, strict=False), set()),
        (_C, _R, _function(_C, strict=True), _function(_R, strict=True), set()),
        (_R, _C, _function(_R), _function(_C), set()),
        (
            _A,
            _C,
            _function(_A, type="custom", defer_loading=True, input_examples=[{"q": "x"}]),
            _function(_C),
            {"tool_field:defer_loading", "tool_field:input_examples"},
        ),
    ],
)
def test_function_tool(
    source: Format, to: Format, tool: dict[str, Any], expected: dict[str, Any], lost: set[str]
) -> None:
    tools, choice, dropped = _send(source, to, [tool])
    assert (tools, choice, dropped) == ([expected], None, lost)


_NAMED: dict[Format, dict[str, Any]] = {
    _A: {"type": "tool", "name": "f"},
    _C: {"type": "function", "function": {"name": "f"}},
    _R: {"type": "function", "name": "f"},
}
_CHAT_ALLOWED = {
    "type": "allowed_tools",
    "allowed_tools": {"mode": "required", "tools": [_NAMED[_C]]},
}
_RESPONSES_ALLOWED = {"type": "allowed_tools", "mode": "required", "tools": [_NAMED[_R]]}


@pytest.mark.parametrize(
    ("source", "to", "choice", "expected"),
    [
        *((s, t, _NAMED[s], _NAMED[t]) for s in _NAMED for t in _NAMED if s != t),
        (_A, _C, {"type": "any"}, "required"),
        (_A, _R, {"type": "none"}, "none"),
        (_A, _C, {"type": "auto"}, "auto"),
        (_C, _A, "required", {"type": "any"}),
        (_R, _A, "none", {"type": "none"}),
        (_R, _C, "auto", "auto"),
        (_C, _R, _CHAT_ALLOWED, _RESPONSES_ALLOWED),
        (_R, _C, _RESPONSES_ALLOWED, _CHAT_ALLOWED),
    ],
)
def test_tool_choice(source: Format, to: Format, choice: Any, expected: Any) -> None:
    tools, sent, dropped = _send(source, to, [_function(source), _function(source, "g")], choice)
    assert len(tools) == 2
    assert (sent, dropped) == (expected, set())


@pytest.mark.parametrize(("source", "choice"), [(_C, _CHAT_ALLOWED), (_R, _RESPONSES_ALLOWED)])
def test_anthropic_gets_only_the_allowed_tools(source: Format, choice: dict[str, Any]) -> None:
    tools, sent, _ = _send(source, _A, [_function(source), _function(source, "g")], choice)
    assert [t["name"] for t in tools] == ["f"]
    assert sent == {"type": "any"}


_PLACE = {"type": "approximate", "city": "Paris", "country": "FR"}


@pytest.mark.parametrize(
    ("source", "to", "tool", "expected", "lost"),
    [
        (
            _A,
            _R,
            {
                "type": "web_search_20260318",
                "name": "web_search",
                "max_uses": 5,
                "allowed_domains": ["a.test"],
                "user_location": _PLACE,
            },
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["a.test"]},
                "user_location": _PLACE,
            },
            {"tool_field:max_uses"},
        ),
        (
            _A,
            _R,
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "blocked_domains": ["b.test"],
            },
            {"type": "web_search"},
            {"tool_field:blocked_domains"},
        ),
        (
            _R,
            _A,
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["a.test"]},
                "user_location": _PLACE,
                "search_context_size": "low",
            },
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "allowed_domains": ["a.test"],
                "user_location": _PLACE,
            },
            {"tool_field:search_context_size"},
        ),
        (
            _R,
            _A,
            {"type": "web_search_preview"},
            {"type": "web_search_20250305", "name": "web_search"},
            set(),
        ),
    ],
)
def test_web_search(
    source: Format, to: Format, tool: dict[str, Any], expected: dict[str, Any], lost: set[str]
) -> None:
    tools, _, dropped = _send(source, to, [tool])
    assert (tools, dropped) == ([expected], lost)


@pytest.mark.parametrize(
    ("source", "choice", "expected"),
    [
        (_A, {"type": "tool", "name": "web_search"}, {"type": "web_search"}),
        (_R, {"type": "web_search_preview"}, {"type": "tool", "name": "web_search"}),
    ],
)
def test_forced_web_search(source: Format, choice: Any, expected: Any) -> None:
    tool = {"type": "web_search_20250305", "name": "web_search"}
    if source == "openai_responses":
        tool = {"type": "web_search_preview"}
    _, sent, _ = _send(source, _R if source == "anthropic" else _A, [tool], choice)
    assert sent == expected


@pytest.mark.parametrize(
    ("source", "to", "tool", "lost"),
    [
        (_A, _C, {"type": "web_search_20250305", "name": "web_search"}, "web_search_20250305"),
        (_A, _R, {"type": "bash_20250124", "name": "bash"}, "bash_20250124"),
        (_R, _A, {"type": "file_search", "vector_store_ids": ["v"]}, "file_search"),
        (_R, _C, {"type": "custom", "name": "apply_patch"}, "custom"),
        (_C, _R, {"type": "custom", "custom": {"name": "apply_patch"}}, "custom"),
    ],
)
def test_a_hosted_tool_the_target_lacks_is_dropped_and_named(
    source: Format, to: Format, tool: dict[str, Any], lost: str
) -> None:
    tools, _, dropped = _send(source, to, [tool, _function(source)])
    assert len(tools) == 1
    assert dropped == {f"tool:{lost}"}

    tools, choice, _ = _send(source, to, [tool])
    assert (tools, choice) == (None, None)


@pytest.mark.parametrize(
    ("source", "to", "tools", "choice"),
    [
        (
            _A,
            _C,
            [{"type": "web_search_20250305", "name": "web_search"}, _function(_A)],
            {"type": "tool", "name": "web_search"},
        ),
        (_R, _A, [{"type": "file_search"}, _function(_R)], {"type": "file_search"}),
        # Any call will do, but the only tool that could answer is gone.
        (_R, _A, [{"type": "file_search"}], "required"),
    ],
)
def test_demanding_a_dropped_tool_is_refused(
    source: Format, to: Format, tools: list[dict[str, Any]], choice: Any
) -> None:
    with pytest.raises(UntranslatableRequest, match="provider 'up' cannot run") as refused:
        _send(source, to, tools, choice)
    assert refused.value.param == "tool_choice"


def test_required_is_fine_while_a_tool_is_left() -> None:
    tools, choice, _ = _send(_R, _A, [{"type": "file_search"}, _function(_R)], "required")
    assert ([t["name"] for t in tools], choice) == (["f"], {"type": "any"})
