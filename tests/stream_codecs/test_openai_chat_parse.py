"""OpenAI Chat stream parse tests — usage accumulation and the single terminal delta.

Events go through `ensure_terminal`, as in the pipeline: it owns the single
terminal delta, the parser the per-chunk usage it merges.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import orjson

from rosetta.ir.events import (
    ErrorEvent,
    MessageDeltaEvent,
    MessageStopEvent,
)
from rosetta.stream_codecs import openai_chat as oc_stream
from rosetta.stream_codecs.terminal import ensure_terminal


def _chunk(payload: dict[str, object]) -> bytes:
    return b"data: " + orjson.dumps(payload) + b"\n\n"  # type: ignore[arg-type]


async def _feed(*parts: bytes) -> AsyncIterator[bytes]:
    for p in parts:
        yield p


async def _parse(*parts: bytes) -> list[object]:
    events = ensure_terminal(oc_stream.parse(_feed(*parts)), requested_model="m")
    return [ev async for ev in events]


def _deltas(events: list[object]) -> list[MessageDeltaEvent]:
    return [e for e in events if isinstance(e, MessageDeltaEvent)]


async def test_chat_stream_usage_after_finish_then_done_single_delta() -> None:
    """Usage-only chunk after finish_reason: one delta, terminal, fully populated.

    Fixture from the live octo probe: finish chunk with null usage, then a
    choices-empty usage chunk, then [DONE].
    """
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "max_tokens"}],
                "usage": None,
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [],
                "usage": {
                    "prompt_tokens": 18,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 7},
                },
            }
        ),
        b"data: [DONE]\n\n",
    )

    deltas = _deltas(events)
    assert len(deltas) == 1, "must emit exactly one MessageDeltaEvent"
    # Terminal: emitted after the usage chunk, immediately before message_stop.
    assert isinstance(events[-2], MessageDeltaEvent)
    assert isinstance(events[-1], MessageStopEvent)

    delta = deltas[0]
    assert delta.usage is not None
    assert delta.usage.input_tokens == 18
    assert delta.usage.output_tokens == 40
    assert delta.usage.cache_read_input_tokens == 7
    assert delta.stop is not None
    assert delta.stop.normalized == "max_tokens"
    assert delta.stop.provider_raw == "max_tokens"


async def test_chat_stream_usage_inline_on_finish_chunk_single_delta() -> None:
    """Usage inlined on the finish_reason chunk yields the same single-delta outcome."""
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            }
        ),
        b"data: [DONE]\n\n",
    )

    deltas = _deltas(events)
    assert len(deltas) == 1
    assert isinstance(events[-2], MessageDeltaEvent)
    assert isinstance(events[-1], MessageStopEvent)

    delta = deltas[0]
    assert delta.usage is not None
    assert delta.usage.input_tokens == 5
    assert delta.usage.output_tokens == 2
    assert delta.usage.cache_read_input_tokens == 3
    assert delta.stop is not None
    assert delta.stop.normalized == "end_turn"


async def test_chat_stream_usage_on_trailing_chunk_with_empty_choice_delta() -> None:
    """Usage on a chunk whose `choices` holds one empty delta is still reported.

    Shape from a live LiteLLM proxy (Bedrock backend): finish chunk without
    usage, then the usage chunk with a non-empty `choices` list, then [DONE].
    """
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"finish_reason": "length", "index": 0, "delta": {}}],
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {}}],
                "usage": {
                    "prompt_tokens": 25794,
                    "completion_tokens": 8,
                    "prompt_tokens_details": {"cached_tokens": 25769, "cache_write_tokens": 0},
                },
            }
        ),
        b"data: [DONE]\n\n",
    )

    deltas = _deltas(events)
    assert len(deltas) == 1
    delta = deltas[0]
    assert delta.usage is not None
    assert delta.usage.input_tokens == 25794
    assert delta.usage.output_tokens == 8
    assert delta.usage.cache_read_input_tokens == 25769
    assert delta.stop is not None
    assert delta.stop.normalized == "max_tokens"


async def test_chat_stream_usage_absent_when_upstream_sends_none() -> None:
    """Stream ending without any usage: one delta before stop, usage not reported."""
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": None,
            }
        ),
        b"data: [DONE]\n\n",
    )

    deltas = _deltas(events)
    assert len(deltas) == 1
    assert isinstance(events[-2], MessageDeltaEvent)
    assert isinstance(events[-1], MessageStopEvent)

    assert deltas[0].usage is None


async def test_chat_stream_without_finish_reason_ends_in_error() -> None:
    """No finish_reason ever, [DONE] arrives: an error, never a fabricated stop."""
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
            }
        ),
        b"data: [DONE]\n\n",
    )

    assert _deltas(events) == []
    assert events[-1] == ErrorEvent(
        error_type="api_error", message="upstream stream ended before completion"
    )


async def test_chat_stream_usage_flushed_on_exhaustion_without_done() -> None:
    """Upstream closes without [DONE]: delta + stop still flush, well-formed."""
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
            }
        ),
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 4},
            }
        ),
    )

    deltas = _deltas(events)
    assert len(deltas) == 1
    assert isinstance(events[-2], MessageDeltaEvent)
    assert isinstance(events[-1], MessageStopEvent)

    delta = deltas[0]
    assert delta.usage is not None
    assert delta.usage.input_tokens == 9
    assert delta.usage.output_tokens == 4
    assert delta.stop is not None
    assert delta.stop.normalized == "max_tokens"


async def test_chat_stream_usage_double_done_emits_single_terminal_pair() -> None:
    """A pathological double [DONE] must not re-emit the terminal pair."""
    events = await _parse(
        _chunk(
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        ),
        b"data: [DONE]\n\n",
        b"data: [DONE]\n\n",
    )

    assert len(_deltas(events)) == 1
    assert sum(isinstance(e, MessageStopEvent) for e in events) == 1
