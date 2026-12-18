"""The runaway-whitespace guard on tool-call arguments from OpenAI-format upstreams."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import orjson
import pytest

from rosetta.config import Format
from rosetta.ir.events import CanonicalStreamEvent, ErrorEvent, PartDeltaEvent, PartStartEvent
from rosetta.observability import setup_logging
from rosetta.stream_codecs.runaway import RUNAWAY_MESSAGE, abort_runaway_whitespace
from tests.support.contracts import parse_sse, validate_anthropic_stream
from tests.support.upstream import FakeUpstream, build_client, load_fixture

_RUNAWAY = ErrorEvent(status=502, message=RUNAWAY_MESSAGE)


async def _guard(*deltas: tuple[int, str]) -> list[CanonicalStreamEvent]:
    async def source() -> AsyncGenerator[CanonicalStreamEvent]:
        for index in sorted({i for i, _ in deltas}):
            yield PartStartEvent(index=index, part_type="tool_call", call_id=f"c{index}", name="f")
        for index, text in deltas:
            yield PartDeltaEvent(index=index, delta_type="json", text=text)

    return [e async for e in abort_runaway_whitespace(source())]


_PRETTY_DEEP = json.dumps({"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": 1}}}}}}}}, indent=4)


@pytest.mark.parametrize(
    ("deltas", "aborted"),
    [
        # 256 whitespace characters between tokens are allowed, the 257th is a runaway.
        (((0, '{"a": 1,' + " " * 128), (0, "\n" * 128), (0, '"b": 2}')), False),
        (((0, '{"a": 1,' + " " * 128), (0, "\n" * 129)), True),
        # Pretty-printed arguments 8 levels deep: a line break and 32 spaces between tokens.
        (((0, _PRETTY_DEEP),), False),
        # Whitespace inside a string is content: indented code a tool writes.
        (((0, '{"code": "' + " " * 400 + 'x"}'),), False),
        (((0, '{"code": "a\\"' + " " * 400), (0, '"}')), False),
        # An escape split across deltas still leaves the string open.
        (((0, '{"code": "a\\'), (0, '"' + " " * 400 + '"}')), False),
        # Each tool call counts its own run.
        (((0, '{"a":' + " " * 200), (1, '{"b":' + " " * 200)), False),
        (((0, '{"a":' + " " * 200), (0, "1" + " " * 200)), False),
    ],
    ids=[
        "256-allowed",
        "257-aborts",
        "pretty-printed-deep",
        "string-content",
        "escaped-quote",
        "split-escape",
        "per-call",
        "reset-by-token",
    ],
)
async def test_whitespace_outside_strings_is_counted(
    deltas: tuple[tuple[int, str], ...], aborted: bool
) -> None:
    out = await _guard(*deltas)
    assert (out[-1] == _RUNAWAY) is aborted
    assert (_RUNAWAY in out) is aborted


@pytest.fixture
def _info_logging() -> Iterator[None]:
    setup_logging("info")
    yield
    setup_logging("info")


@pytest.mark.usefixtures("_info_logging")
@pytest.mark.parametrize(
    ("fmt", "path"), [("openai_chat", "/chat/completions"), ("openai_responses", "/responses")]
)
def test_a_runaway_upstream_is_cut_off_with_one_error(
    fmt: Format, path: str, capsys: pytest.CaptureFixture[str]
) -> None:
    chunk_size = 256
    total_chunks = -(-len(load_fixture(fmt, "runaway_whitespace")) // chunk_size)
    fake = FakeUpstream()
    fake.add_sse("up", path, "runaway_whitespace", chunk_size=chunk_size)
    config: dict[str, Any] = {
        "log_completed": True,
        "providers": {"up": {"format": fmt, "base_url": "https://up.test/v1", "api_key": "k"}},
    }
    body = {
        "model": "up/m",
        "max_tokens": 64,
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with build_client(config, fake) as client:
        capsys.readouterr()
        with client.stream("POST", "/v1/messages", json=body) as r:
            raw = b"".join(r.iter_bytes())
        closed = fake.streams_closed

    validate_anthropic_stream(raw)
    errors = [orjson.loads(e.data) for e in parse_sse(raw) if e.event == "error"]
    assert errors == [
        {
            "type": "error",
            "error": {"type": "api_error", "message": RUNAWAY_MESSAGE},
            "request_id": r.headers["x-request-id"],
        }
    ]
    assert closed == 1
    assert fake.chunks_served < total_chunks
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    [completed] = [line for line in lines if line["event"] == "request_completed"]
    assert completed["error"] == "runaway_whitespace"
