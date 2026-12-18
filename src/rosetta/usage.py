"""Token usage: the one mapping between each format's usage object and the IR's.

IR `Usage.input_tokens` counts every prompt token, cache reads and writes
included, as OpenAI's `prompt_tokens` and `input_tokens` do. Anthropic's
`input_tokens` is only the uncached remainder ("Total input tokens … is the
summation of input_tokens, cache_creation_input_tokens, and
cache_read_input_tokens", https://platform.claude.com/docs/en/api/http/beta/messages/create).

The `from_*` functions set only the fields the upstream reported, so a
stream's usage can be merged per field (`ensure_terminal`); the `to_*`
functions write every field the client's format defines.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rosetta.ir.response import Usage


def _count(value: object) -> int:
    """A reported token count; null, negative or non-numeric counts are 0."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return max(int(value), 0)


def _details(usage: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    details = usage.get(key)
    return details if isinstance(details, Mapping) else {}


def from_anthropic(usage: Mapping[str, Any]) -> Usage:
    """IR usage from an Anthropic `usage` object, its cache counts added to the input."""
    reported: dict[str, int] = {}
    read = _count(usage.get("cache_read_input_tokens"))
    creation = _count(usage.get("cache_creation_input_tokens"))
    if any(
        k in usage
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    ):
        reported["input_tokens"] = _count(usage.get("input_tokens")) + read + creation
        reported["cache_read_input_tokens"] = read
        reported["cache_creation_input_tokens"] = creation
    if "output_tokens" in usage:
        reported["output_tokens"] = _count(usage.get("output_tokens"))
    thinking = _details(usage, "output_tokens_details")
    if "thinking_tokens" in thinking:
        reported["reasoning_tokens"] = _count(thinking.get("thinking_tokens"))
    return Usage(**reported)


def to_anthropic(usage: Usage) -> dict[str, Any]:
    out: dict[str, Any] = {
        "input_tokens": max(
            usage.input_tokens - usage.cache_read_input_tokens - usage.cache_creation_input_tokens,
            0,
        ),
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens,
    }
    if usage.reasoning_tokens:
        out["output_tokens_details"] = {"thinking_tokens": usage.reasoning_tokens}
    return out


def _openai(
    usage: Mapping[str, Any], inputs: str, outputs: str, input_details: str, output_details: str
) -> Usage:
    prompt = _details(usage, input_details)
    completion = _details(usage, output_details)
    reported: dict[str, int] = {}
    for ir_field, value, present in (
        ("input_tokens", usage.get(inputs), inputs in usage),
        ("output_tokens", usage.get(outputs), outputs in usage),
        ("cache_read_input_tokens", prompt.get("cached_tokens"), "cached_tokens" in prompt),
        (
            "cache_creation_input_tokens",
            prompt.get("cache_write_tokens"),
            "cache_write_tokens" in prompt,
        ),
        ("reasoning_tokens", completion.get("reasoning_tokens"), "reasoning_tokens" in completion),
    ):
        if present:
            reported[ir_field] = _count(value)
    return Usage(**reported)


def from_chat(usage: Mapping[str, Any]) -> Usage:
    return _openai(
        usage,
        "prompt_tokens",
        "completion_tokens",
        "prompt_tokens_details",
        "completion_tokens_details",
    )


def to_chat(usage: Usage) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
        "prompt_tokens_details": {
            "cached_tokens": usage.cache_read_input_tokens,
            "cache_write_tokens": usage.cache_creation_input_tokens,
        },
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    }


def from_responses(usage: Mapping[str, Any]) -> Usage:
    return _openai(
        usage, "input_tokens", "output_tokens", "input_tokens_details", "output_tokens_details"
    )


def to_responses(usage: Usage) -> dict[str, Any]:
    return {
        "input_tokens": usage.input_tokens,
        "input_tokens_details": {
            "cached_tokens": usage.cache_read_input_tokens,
            "cache_write_tokens": usage.cache_creation_input_tokens,
        },
        "output_tokens": usage.output_tokens,
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }
