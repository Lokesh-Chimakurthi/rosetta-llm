"""Keepalives on quiet streams (`stream_codecs/keepalive.py`).

The rules are checked on `keepalive()` directly, with a source that yields
only when the test releases it, so what a test asserts never depends on how
fast the runner is. The app tests only prove the stage is wired in: an
interval 20 times shorter than the upstream's pauses.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import pytest

from rosetta.config import Format
from rosetta.observability import setup_logging, sub_request_log
from rosetta.stream_codecs.keepalive import (
    ANTHROPIC_PING,
    KEEPALIVE_COMMENT,
    QUEUE_SIZE,
    keepalive,
)
from tests.support.contracts import (
    parse_sse,
    validate_anthropic_stream,
    validate_chat_stream,
)
from tests.support.upstream import FakeUpstream, build_client, load_fixture

_TICK = 0.001
_KEEPALIVES = (KEEPALIVE_COMMENT, ANTHROPIC_PING)
_INTERVAL = 0.01
_PAUSE = 0.2


async def _gated(*steps: tuple[asyncio.Event, bytes]) -> AsyncGenerator[bytes]:
    for gate, chunk in steps:
        await gate.wait()
        yield chunk


async def _until_chunk(stream: AsyncGenerator[bytes]) -> tuple[list[bytes], bytes | None]:
    """The keepalives before the next source chunk, and that chunk (None at the end)."""
    keepalives: list[bytes] = []
    async for item in stream:
        if item not in _KEEPALIVES:
            return keepalives, item
        keepalives.append(item)
    return keepalives, None


@pytest.mark.parametrize(
    ("anthropic", "after_start"), [(True, ANTHROPIC_PING), (False, KEEPALIVE_COMMENT)]
)
async def test_quiet_source_gets_comments_then_its_format_keepalive(
    anthropic: bool, after_start: bytes
) -> None:
    first, second = asyncio.Event(), asyncio.Event()
    with sub_request_log("m") as rec:
        stream = keepalive(
            _gated((first, b"A"), (second, b"B")), interval_s=_TICK, anthropic=anthropic
        )
        # The source is held, so only keepalives can come out.
        assert [await anext(stream), await anext(stream)] == [KEEPALIVE_COMMENT] * 2
        first.set()
        before_a, a = await _until_chunk(stream)
        assert (set(before_a) <= {KEEPALIVE_COMMENT}, a) == (True, b"A")
        assert [await anext(stream), await anext(stream)] == [after_start] * 2
        second.set()
        before_b, b = await _until_chunk(stream)
        assert (set(before_b) <= {after_start}, b) == (True, b"B")
        tail, end = await _until_chunk(stream)
        assert end is None
    assert rec.keepalives == 4 + len(before_a) + len(before_b) + len(tail)


async def test_zero_interval_sends_no_keepalive() -> None:
    gate = asyncio.Event()
    asyncio.get_running_loop().call_later(0.01, gate.set)
    out = [item async for item in keepalive(_gated((gate, b"A")), interval_s=0, anthropic=True)]
    assert out == [b"A"]


async def _count(n: int, produced: list[int], closed: list[bool]) -> AsyncGenerator[bytes]:
    try:
        for i in range(n):
            produced.append(i)
            yield b"data: %d\n\n" % i
    finally:
        closed.append(True)


async def test_the_producer_reads_ahead_at_most_the_queue_bound() -> None:
    produced: list[int] = []
    closed: list[bool] = []
    stream = keepalive(_count(1000, produced, closed), interval_s=10, anthropic=False)
    assert await anext(stream) == b"data: 0\n\n"
    for _ in range(QUEUE_SIZE * 2):
        await asyncio.sleep(0)
    # One consumed, a full queue, and one blocked in put: backpressure, not buffering.
    assert len(produced) == QUEUE_SIZE + 2
    await stream.aclose()
    assert closed == [True]


async def test_closing_the_stream_closes_its_source_at_once() -> None:
    closed: list[bool] = []

    async def slow() -> AsyncGenerator[bytes]:
        try:
            yield b"data: 1\n\n"
            await asyncio.Event().wait()
            yield b"data: 2\n\n"
        finally:
            closed.append(True)

    stream = keepalive(slow(), interval_s=10, anthropic=False)
    assert await anext(stream) == b"data: 1\n\n"
    await stream.aclose()
    assert closed == [True]


async def test_a_source_failure_reaches_the_consumer() -> None:
    async def failing() -> AsyncGenerator[bytes]:
        yield b"data: 1\n\n"
        raise ValueError("upstream broke")

    stream = keepalive(failing(), interval_s=10, anthropic=False)
    assert await anext(stream) == b"data: 1\n\n"
    with pytest.raises(ValueError, match="upstream broke"):
        await anext(stream)


@pytest.fixture
def _debug_logging() -> Iterator[None]:
    setup_logging("debug")
    yield
    setup_logging("info")


def _stream(inbound: Format, interval: float, capsys: pytest.CaptureFixture[str]) -> bytes:
    upstream = load_fixture("openai_chat", "text")
    fake = FakeUpstream()
    # Two pieces, each after a pause: one before the stream starts, one inside it.
    fake.add_sse(
        "chat", "/chat/completions", upstream, chunk_size=len(upstream) // 2 + 1, delay_s=_PAUSE
    )
    config: dict[str, Any] = {
        "proxy": {"stream_keepalive_seconds": interval},
        "providers": {
            "chat": {"format": "openai_chat", "base_url": "https://chat.test/v1", "api_key": "k"}
        },
    }
    hi = [{"role": "user", "content": "hi"}]
    if inbound == "anthropic":
        path = "/v1/messages"
        body: dict[str, Any] = {"model": "chat/m", "max_tokens": 8, "messages": hi, "stream": True}
    else:
        path, body = "/v1/responses", {"model": "chat/m", "input": "hi", "stream": True}
    with build_client(config, fake) as client:
        capsys.readouterr()
        with client.stream("POST", path, json=body) as r:
            return b"".join(r.iter_bytes())


def _summary_keepalives(capsys: pytest.CaptureFixture[str]) -> list[int]:
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    return [line["keepalives"] for line in lines if line["event"] == "stream_summary"]


@pytest.mark.usefixtures("_debug_logging")
def test_translated_anthropic_stream_gets_keepalives(capsys: pytest.CaptureFixture[str]) -> None:
    raw = _stream("anthropic", _INTERVAL, capsys)
    head, _, rest = raw.partition(b"event: message_start")
    assert KEEPALIVE_COMMENT in head
    assert ANTHROPIC_PING in rest
    validate_anthropic_stream(raw)
    assert _summary_keepalives(capsys) == [
        head.count(KEEPALIVE_COMMENT) + rest.count(ANTHROPIC_PING)
    ]


@pytest.mark.usefixtures("_debug_logging")
def test_translated_responses_stream_gets_comments(capsys: pytest.CaptureFixture[str]) -> None:
    raw = _stream("openai_responses", _INTERVAL, capsys)
    assert KEEPALIVE_COMMENT in raw
    assert b"event: ping" not in raw
    assert [e.data for e in parse_sse(raw) if "ping" in e.data] == []
    assert _summary_keepalives(capsys) == [raw.count(KEEPALIVE_COMMENT)]


def test_zero_sends_no_keepalive_through_the_app(capsys: pytest.CaptureFixture[str]) -> None:
    raw = _stream("anthropic", 0, capsys)
    assert KEEPALIVE_COMMENT not in raw
    assert ANTHROPIC_PING not in raw
    validate_anthropic_stream(raw)


def test_chat_stream_with_keepalives_stays_valid(capsys: pytest.CaptureFixture[str]) -> None:
    upstream = load_fixture("anthropic", "text")
    fake = FakeUpstream()
    fake.add_sse("anth", "/messages", upstream, chunk_size=len(upstream) // 2 + 1, delay_s=_PAUSE)
    config: dict[str, Any] = {
        "proxy": {"stream_keepalive_seconds": _INTERVAL},
        "providers": {
            "anth": {"format": "anthropic", "base_url": "https://anth.test/v1", "api_key": "k"}
        },
    }
    body = {"model": "anth/m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    with (
        build_client(config, fake) as client,
        client.stream("POST", "/v1/chat/completions", json=body) as r,
    ):
        raw = b"".join(r.iter_bytes())
    assert KEEPALIVE_COMMENT in raw
    validate_chat_stream(raw, include_usage=False)
