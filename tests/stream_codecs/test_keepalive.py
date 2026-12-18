"""Keepalives on quiet translated streams (`stream_codecs/keepalive.py`).

Timing uses an interval of 50 ms against upstream pauses of 200 ms (4x), so
each pause holds keepalives on any CI runner.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import pytest

from rosetta.config import Format
from rosetta.observability import setup_logging
from rosetta.stream_codecs.keepalive import QUEUE_SIZE, keepalive
from tests.support.contracts import (
    parse_sse,
    validate_anthropic_stream,
    validate_chat_stream,
)
from tests.support.upstream import FakeUpstream, build_client, load_fixture

_INTERVAL = 0.05
_PAUSE = 0.2
_COMMENT = b": keepalive\n\n"
_PING = b'event: ping\ndata: {"type":"ping"}\n\n'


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
def test_anthropic_clients_get_comments_before_message_start_then_pings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _stream("anthropic", _INTERVAL, capsys)
    head, _, rest = raw.partition(b"event: message_start")
    assert head.startswith(_COMMENT)
    assert head == _COMMENT * head.count(_COMMENT)
    assert _PING in rest
    assert _COMMENT not in rest
    validate_anthropic_stream(raw)
    assert _summary_keepalives(capsys) == [head.count(_COMMENT) + rest.count(_PING)]


@pytest.mark.usefixtures("_debug_logging")
def test_other_clients_get_only_comments(capsys: pytest.CaptureFixture[str]) -> None:
    raw = _stream("openai_responses", _INTERVAL, capsys)
    first_event = raw.index(b"event: response.created")
    assert raw[:first_event].count(_COMMENT) >= 1
    assert raw[first_event:].count(_COMMENT) >= 1
    assert b"event: ping" not in raw
    assert [e.data for e in parse_sse(raw) if "ping" in e.data] == []
    assert _summary_keepalives(capsys) == [raw.count(_COMMENT)]


def test_zero_sends_no_keepalive(capsys: pytest.CaptureFixture[str]) -> None:
    raw = _stream("anthropic", 0, capsys)
    assert _COMMENT not in raw
    assert _PING not in raw
    validate_anthropic_stream(raw)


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
    await asyncio.sleep(_INTERVAL)
    # One consumed, a full queue, and one blocked in put: backpressure, not buffering.
    assert len(produced) <= QUEUE_SIZE + 2
    await stream.aclose()
    assert closed == [True]


async def test_closing_the_stream_closes_its_source_at_once() -> None:
    closed: list[bool] = []

    async def slow() -> AsyncGenerator[bytes]:
        try:
            yield b"data: 1\n\n"
            await asyncio.sleep(3600)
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
    assert raw.count(_COMMENT) >= 2
    validate_chat_stream(raw, include_usage=False)
