"""What a request becomes in another format: every field mapped, or dropped and named."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Format
from rosetta.ir.errors import UntranslatableRequest
from tests.support.render import translate

_USER: dict[Format, dict[str, Any]] = {
    "anthropic": {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    "openai_chat": {"messages": [{"role": "user", "content": "hi"}]},
    "openai_responses": {"input": "hi"},
}

# Fields only the source format defines.
_FOREIGN: list[tuple[Format, Format, dict[str, Any]]] = [
    (
        "openai_chat",
        "anthropic",
        {
            "stream_options": {"include_usage": True},
            "n": 2,
            "logprobs": True,
            "service_tier": "flex",
            "store": True,
        },
    ),
    ("openai_chat", "openai_responses", {"n": 2, "logprobs": True}),
    (
        "anthropic",
        "openai_chat",
        {
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "service_tier": "standard_only",
        },
    ),
    (
        "anthropic",
        "openai_responses",
        {
            "safeguards": [{"type": "dangerous_tool_use"}],
            "service_tier": "standard_only",
        },
    ),
    ("openai_responses", "openai_chat", {"truncation": "auto", "background": True}),
    ("openai_responses", "anthropic", {"truncation": "auto", "service_tier": "flex"}),
]


@pytest.mark.parametrize(("source", "to", "fields"), _FOREIGN)
def test_foreign_fields_are_dropped_and_named(
    source: Format, to: Format, fields: dict[str, Any]
) -> None:
    body, dropped = translate(source, to, {**_USER[source], **fields})
    assert not fields.keys() & body.keys()
    assert dropped == fields.keys()


def test_a_null_field_was_never_set() -> None:
    _, dropped = translate(
        "openai_chat", "anthropic", {**_USER["openai_chat"], "logit_bias": None}
    )
    assert dropped == set()


@pytest.mark.parametrize(
    ("source", "to"), [("openai_chat", "openai_responses"), ("openai_responses", "openai_chat")]
)
def test_fields_both_openai_formats_define_cross_unchanged(source: Format, to: Format) -> None:
    shared = {
        "service_tier": "flex",
        "store": False,
        "prompt_cache_options": {"ttl": "30m"},
        "prompt_cache_retention": "24h",
    }
    body, dropped = translate(source, to, {**_USER[source], **shared})
    assert body.items() >= shared.items()
    assert dropped == set()


_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_OPTIONAL: dict[str, Any] = {**_SCHEMA, "required": []}
_CHAT_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "place", "description": "A place.", "schema": _SCHEMA, "strict": True},
}
_RESPONSES_FORMAT = {
    "type": "json_schema",
    "name": "place",
    "description": "A place.",
    "schema": _SCHEMA,
    "strict": True,
}
_ANTHROPIC_FORMAT = {"type": "json_schema", "schema": _SCHEMA}
_TOOL: dict[Format, dict[str, Any]] = {
    "anthropic": {"name": "f", "input_schema": {"type": "object", "properties": {}}},
    "openai_chat": {"type": "function", "function": {"name": "f", "parameters": {}}},
    "openai_responses": {"type": "function", "name": "f", "parameters": {}, "strict": None},
}
# Claude Code's `metadata.user_id` is a JSON object longer than OpenAI's 128 characters.
_LONG_ID = "u" * 129

# (source, target, request fields) -> (fields the body holds, names dropped).
_MAPPED: list[tuple[Format, Format, dict[str, Any], dict[str, Any], set[str]]] = [
    # Structured output.
    (
        "openai_chat",
        "openai_responses",
        {"response_format": _CHAT_FORMAT},
        {"text": {"format": _RESPONSES_FORMAT}},
        set(),
    ),
    (
        "openai_responses",
        "openai_chat",
        {"text": {"format": _RESPONSES_FORMAT, "verbosity": "low"}},
        {"response_format": _CHAT_FORMAT},
        {"text.verbosity"},
    ),
    (
        "openai_chat",
        "openai_responses",
        {"response_format": {"type": "json_object"}},
        {"text": {"format": {"type": "json_object"}}},
        set(),
    ),
    (
        "openai_chat",
        "anthropic",
        {"response_format": _CHAT_FORMAT},
        {"output_config": {"format": _ANTHROPIC_FORMAT}},
        set(),
    ),
    (
        "openai_responses",
        "anthropic",
        {"text": {"format": _RESPONSES_FORMAT}},
        {"output_config": {"format": _ANTHROPIC_FORMAT}},
        set(),
    ),
    (
        "anthropic",
        "openai_chat",
        {"output_config": {"format": _ANTHROPIC_FORMAT}},
        # OpenAI requires a name, and Anthropic's format has none.
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": _SCHEMA, "strict": True},
            }
        },
        set(),
    ),
    # An optional property: Anthropic enforces such a schema, OpenAI's strict mode refuses it.
    (
        "anthropic",
        "openai_responses",
        {"output_config": {"format": {"type": "json_schema", "schema": _OPTIONAL}}},
        {"text": {"format": {"type": "json_schema", "name": "response", "schema": _OPTIONAL}}},
        set(),
    ),
    # The end user.
    (
        "openai_chat",
        "anthropic",
        {"user": "old", "safety_identifier": "u-1"},
        {"metadata": {"user_id": "u-1"}},
        set(),
    ),
    ("openai_chat", "anthropic", {"user": "u-1"}, {"metadata": {"user_id": "u-1"}}, set()),
    ("openai_chat", "anthropic", {"user": "u" * 513}, {}, {"user_id"}),
    ("openai_chat", "anthropic", {"user": "u" * 512}, {"metadata": {"user_id": "u" * 512}}, set()),
    ("openai_chat", "openai_responses", {"user": "u-1"}, {"safety_identifier": "u-1"}, set()),
    (
        "openai_responses",
        "openai_chat",
        {"safety_identifier": "u-1"},
        {"safety_identifier": "u-1"},
        set(),
    ),
    ("anthropic", "openai_chat", {"metadata": {"user_id": "u-1"}}, {}, {"metadata.user_id"}),
    (
        "anthropic",
        "openai_responses",
        {"metadata": {"user_id": "u" * 128}},
        {"safety_identifier": "u" * 128},
        set(),
    ),
    (
        "anthropic",
        "openai_responses",
        {"metadata": {"user_id": _LONG_ID}},
        # printf 'u%.0s' {1..129} | shasum -a 256
        {"safety_identifier": "4d9221bd88fe7fa3f1cdc7d81c70b9484f37615f92178eafa3f6c525e6fa786f"},
        set(),
    ),
    # Tags and cache keys.
    ("openai_chat", "openai_responses", {"metadata": {"k": "v"}}, {"metadata": {"k": "v"}}, set()),
    (
        "openai_responses",
        "openai_chat",
        {"metadata": {"k": "v"}, "store": True},
        {"metadata": {"k": "v"}, "store": True},
        set(),
    ),
    # OpenAI refuses metadata on a Chat request that is not stored.
    ("openai_responses", "openai_chat", {"metadata": {"k": "v"}}, {}, {"metadata"}),
    ("openai_chat", "anthropic", {"metadata": {"k": "v"}}, {}, {"metadata"}),
    (
        "openai_chat",
        "openai_responses",
        {"prompt_cache_key": "k"},
        {"prompt_cache_key": "k"},
        set(),
    ),
    (
        "openai_responses",
        "openai_chat",
        {"prompt_cache_key": "k"},
        {"prompt_cache_key": "k"},
        set(),
    ),
    ("openai_chat", "anthropic", {"prompt_cache_key": "k"}, {}, {"prompt_cache_key"}),
    # Chat only.
    ("openai_chat", "anthropic", {"seed": 7}, {}, {"seed"}),
    ("openai_chat", "openai_responses", {"seed": 7, "stop": ["a"]}, {}, {"seed", "stop"}),
    # Anthropic only.
    ("anthropic", "openai_chat", {"top_k": 5}, {}, {"top_k"}),
    (
        "anthropic",
        "openai_responses",
        {"top_k": 5, "stop_sequences": ["a"]},
        {},
        {"top_k", "stop_sequences"},
    ),
]
# What the plain request of `_USER` always becomes. `store` is only added for Responses.
_BASE_KEYS = {
    "model",
    "messages",
    "input",
    "max_tokens",
    "max_output_tokens",
}


@pytest.mark.parametrize(("source", "to", "fields", "expected", "lost"), _MAPPED)
def test_request_parameters(
    source: Format, to: Format, fields: dict[str, Any], expected: dict[str, Any], lost: set[str]
) -> None:
    body, dropped = translate(source, to, {**_USER[source], **fields})
    if to == "openai_responses":
        assert body.pop("store") is False
    assert {k: v for k, v in body.items() if k not in _BASE_KEYS} == expected
    assert dropped == lost


@pytest.mark.parametrize(
    ("source", "to", "one_at_a_time", "expected"),
    [
        (
            "openai_chat",
            "anthropic",
            {"parallel_tool_calls": False},
            {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
        ),
        (
            "openai_responses",
            "anthropic",
            {"parallel_tool_calls": False, "tool_choice": "required"},
            {"tool_choice": {"type": "any", "disable_parallel_tool_use": True}},
        ),
        # Anthropic defines the flag on every choice but `none`.
        (
            "openai_chat",
            "anthropic",
            {"parallel_tool_calls": False, "tool_choice": "none"},
            {"tool_choice": {"type": "none"}},
        ),
        (
            "anthropic",
            "openai_chat",
            {"tool_choice": {"type": "any", "disable_parallel_tool_use": True}},
            {"tool_choice": "required", "parallel_tool_calls": False},
        ),
        (
            "openai_chat",
            "openai_responses",
            {"parallel_tool_calls": False, "tool_choice": "auto"},
            {"tool_choice": "auto", "parallel_tool_calls": False},
        ),
    ],
)
def test_one_tool_call_at_a_time(
    source: Format, to: Format, one_at_a_time: dict[str, Any], expected: dict[str, Any]
) -> None:
    body, dropped = translate(
        source, to, {**_USER[source], "tools": [_TOOL[source]], **one_at_a_time}
    )
    ignored = {*_BASE_KEYS, "tools", "store"}
    assert {k: v for k, v in body.items() if k not in ignored} == expected
    assert dropped == set()


@pytest.mark.parametrize("to", ["anthropic", "openai_responses"])
def test_parallel_tool_calls_means_nothing_without_tools(to: Format) -> None:
    body, dropped = translate(
        "openai_chat", to, {**_USER["openai_chat"], "parallel_tool_calls": False}
    )
    assert not {"tool_choice", "parallel_tool_calls"} & body.keys()
    assert dropped == {"parallel_tool_calls"}


@pytest.mark.parametrize(
    ("source", "fields", "param"),
    [
        ("openai_chat", {"response_format": {"type": "json_object"}}, "response_format"),
        ("openai_responses", {"text": {"format": {"type": "json_object"}}}, "text.format"),
    ],
)
def test_schemaless_json_is_refused_for_anthropic(
    source: Format, fields: dict[str, Any], param: str
) -> None:
    with pytest.raises(UntranslatableRequest) as refused:
        translate(source, "anthropic", {**_USER[source], **fields})
    assert str(refused.value) == (
        "response_format json_object is not supported by provider 'up'; use json_schema"
    )
    assert refused.value.param == param


def test_a_clients_cache_key_wins_over_the_derived_one() -> None:
    body, _ = translate(
        "openai_chat",
        "openai_responses",
        {**_USER["openai_chat"], "prompt_cache_key": "mine", "user": "u-1"},
        prompt_cache=True,
    )
    assert body["prompt_cache_key"] == "mine"
