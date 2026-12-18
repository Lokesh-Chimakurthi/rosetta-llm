"""Stop-reason mapping (`rosetta.stop_reasons`), table by table.

Expected values come from each format's vocabulary: Anthropic's stop_reason
enum, Chat's finish_reason enum, and the Responses status with
incomplete_details.reason.
"""

from __future__ import annotations

import pytest

from rosetta.stop_reasons import (
    StopReason,
    from_anthropic,
    from_chat,
    from_responses,
    to_anthropic,
    to_chat,
    to_responses,
)

_ALL = list(StopReason)


@pytest.mark.parametrize("reason", _ALL)
def test_anthropic_values_map_to_themselves_both_ways(reason: StopReason) -> None:
    stop = from_anthropic(reason.value)
    assert (stop.reason, stop.raw, stop.unrecognized) == (reason, reason.value, False)
    assert to_anthropic(reason) == reason.value


def test_an_unknown_anthropic_value_is_end_turn_and_unrecognized() -> None:
    stop = from_anthropic("brand_new", stop_sequence="###")
    assert (stop.reason, stop.raw, stop.stop_sequence, stop.unrecognized) == (
        StopReason.END_TURN,
        "brand_new",
        "###",
        True,
    )


@pytest.mark.parametrize(
    ("finish_reason", "has_tool_calls", "expected", "unrecognized"),
    [
        ("stop", False, StopReason.END_TURN, False),
        ("stop", True, StopReason.TOOL_USE, False),
        ("length", False, StopReason.MAX_TOKENS, False),
        ("length", True, StopReason.MAX_TOKENS, False),
        ("tool_calls", False, StopReason.TOOL_USE, False),
        ("function_call", False, StopReason.TOOL_USE, False),
        ("content_filter", True, StopReason.REFUSAL, False),
        ("eos", False, StopReason.END_TURN, True),
        ("eos", True, StopReason.TOOL_USE, True),
        (None, False, StopReason.END_TURN, False),
        # LiteLLM relays Bedrock's Anthropic stop reason as finish_reason.
        ("max_tokens", False, StopReason.MAX_TOKENS, False),
    ],
)
def test_from_chat(
    finish_reason: str | None, has_tool_calls: bool, expected: StopReason, unrecognized: bool
) -> None:
    stop = from_chat(finish_reason, has_tool_calls=has_tool_calls)
    assert (stop.reason, stop.raw, stop.unrecognized) == (
        expected,
        finish_reason or "",
        unrecognized,
    )


@pytest.mark.parametrize(
    ("status", "incomplete_reason", "has_tool_calls", "expected"),
    [
        ("completed", None, False, (StopReason.END_TURN, "completed", False)),
        ("completed", None, True, (StopReason.TOOL_USE, "completed", False)),
        (
            "incomplete",
            "max_output_tokens",
            False,
            (StopReason.MAX_TOKENS, "max_output_tokens", False),
        ),
        ("incomplete", "content_filter", False, (StopReason.REFUSAL, "content_filter", False)),
        ("incomplete", None, False, (StopReason.MAX_TOKENS, "incomplete", False)),
        ("incomplete", "max_messages", True, (StopReason.MAX_TOKENS, "max_messages", True)),
        ("queued", None, False, (StopReason.END_TURN, "queued", True)),
        ("failed", None, True, None),
        ("cancelled", None, False, None),
    ],
)
def test_from_responses(
    status: str,
    incomplete_reason: str | None,
    has_tool_calls: bool,
    expected: tuple[StopReason, str, bool] | None,
) -> None:
    stop = from_responses(status, incomplete_reason, has_tool_calls=has_tool_calls)
    got = None if stop is None else (stop.reason, stop.raw, stop.unrecognized)
    assert got == expected


@pytest.mark.parametrize(
    ("reason", "chat", "responses"),
    [
        (StopReason.END_TURN, "stop", ("completed", None)),
        (StopReason.STOP_SEQUENCE, "stop", ("completed", None)),
        (StopReason.PAUSE_TURN, "stop", ("completed", None)),
        (StopReason.COMPACTION, "stop", ("completed", None)),
        (StopReason.TOOL_USE, "tool_calls", ("completed", None)),
        # The inverse of from_responses: a content filter's cut is incomplete.
        (StopReason.REFUSAL, "content_filter", ("incomplete", "content_filter")),
        (StopReason.MAX_TOKENS, "length", ("incomplete", "max_output_tokens")),
        (
            StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED,
            "length",
            ("incomplete", "max_output_tokens"),
        ),
    ],
)
def test_to_openai(reason: StopReason, chat: str, responses: tuple[str, str | None]) -> None:
    assert to_chat(reason) == chat
    assert to_responses(reason) == responses
