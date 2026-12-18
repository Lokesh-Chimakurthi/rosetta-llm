"""Stop-reason mapping (`rosetta.stop_reasons`), table by table.

Expected values come from each format's vocabulary: Anthropic's stop_reason
enum, Chat's finish_reason enum, and the Responses status with
incomplete_details.reason.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from rosetta.observability import sub_request_log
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
    assert from_anthropic(reason.value) is reason
    assert to_anthropic(reason) == reason.value


@pytest.mark.parametrize(
    ("finish_reason", "has_tool_calls", "expected"),
    [
        ("stop", False, StopReason.END_TURN),
        ("stop", True, StopReason.TOOL_USE),
        ("length", False, StopReason.MAX_TOKENS),
        ("length", True, StopReason.MAX_TOKENS),
        ("tool_calls", False, StopReason.TOOL_USE),
        ("function_call", False, StopReason.TOOL_USE),
        ("content_filter", True, StopReason.REFUSAL),
        ("eos", False, StopReason.END_TURN),
        ("eos", True, StopReason.TOOL_USE),
        (None, False, StopReason.END_TURN),
        # LiteLLM relays Bedrock's Anthropic stop reason as finish_reason.
        ("max_tokens", False, StopReason.MAX_TOKENS),
    ],
)
def test_from_chat(finish_reason: str | None, has_tool_calls: bool, expected: StopReason) -> None:
    assert from_chat(finish_reason, has_tool_calls=has_tool_calls) is expected


@pytest.mark.parametrize(
    ("status", "incomplete_reason", "has_tool_calls", "expected"),
    [
        ("completed", None, False, StopReason.END_TURN),
        ("completed", None, True, StopReason.TOOL_USE),
        ("incomplete", "max_output_tokens", False, StopReason.MAX_TOKENS),
        ("incomplete", "content_filter", False, StopReason.REFUSAL),
        ("incomplete", "max_messages", True, StopReason.MAX_TOKENS),
        ("failed", None, True, None),
        ("cancelled", None, False, None),
    ],
)
def test_from_responses(
    status: str, incomplete_reason: str | None, has_tool_calls: bool, expected: StopReason | None
) -> None:
    assert from_responses(status, incomplete_reason, has_tool_calls=has_tool_calls) is expected


@pytest.mark.parametrize(
    ("reason", "chat", "responses"),
    [
        (StopReason.END_TURN, "stop", ("completed", None)),
        (StopReason.STOP_SEQUENCE, "stop", ("completed", None)),
        (StopReason.PAUSE_TURN, "stop", ("completed", None)),
        (StopReason.COMPACTION, "stop", ("completed", None)),
        (StopReason.TOOL_USE, "tool_calls", ("completed", None)),
        (StopReason.REFUSAL, "content_filter", ("completed", None)),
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


@pytest.mark.parametrize("reason", _ALL)
def test_every_reason_renders_for_chat(reason: StopReason) -> None:
    assert to_chat(reason) in {"stop", "length", "tool_calls", "content_filter"}


@pytest.mark.parametrize(
    ("call", "recorded"),
    [
        (lambda: from_anthropic("brand_new"), "brand_new"),
        (lambda: from_chat("eos", has_tool_calls=False), "eos"),
        (lambda: from_responses("queued", None, has_tool_calls=False), "queued"),
        (lambda: from_chat("stop", has_tool_calls=False), None),
        (lambda: from_anthropic("end_turn"), None),
    ],
    ids=["anthropic", "chat", "responses", "known-chat", "known-anthropic"],
)
def test_an_unrecognized_upstream_value_is_recorded(
    call: Callable[[], object], recorded: str | None
) -> None:
    with sub_request_log("m") as rec:
        call()
    assert rec.upstream_stop_reason == recorded
