"""What a request becomes in another format: every field mapped, or dropped and named."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Format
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
