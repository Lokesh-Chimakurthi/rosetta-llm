"""The event-stream decoder and encoder (`rosetta.sse`)."""

from __future__ import annotations

import orjson
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rosetta.sse import (
    MAX_EVENT_BYTES,
    EventTooLarge,
    OutboundEvent,
    SSEDecoder,
    SSEEvent,
    encode_sse,
)
from tests.support.contracts import parse_sse


def _decode(*chunks: bytes) -> list[SSEEvent]:
    decoder = SSEDecoder()
    events = [ev for chunk in chunks for ev in decoder.feed(chunk)]
    return events + decoder.flush()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # The WHATWG spec's own examples (section 9.2.6 "Interpreting an event stream").
        (b"data: YHOO\ndata: +2\ndata: 10\n\n", [SSEEvent(None, "YHOO\n+2\n10")]),
        (
            (
                b": test stream\n\ndata: first event\nid: 1\n\ndata:second event\nid\n\n"
                b"data:  third event\n\n"
            ),
            [
                SSEEvent(None, "first event"),
                SSEEvent(None, "second event"),
                SSEEvent(None, " third event"),
            ],
        ),
        (b"data\n\ndata\ndata\n\n", [SSEEvent(None, ""), SSEEvent(None, "\n")]),
        (b"data:test\n\ndata: test\n\n", [SSEEvent(None, "test"), SSEEvent(None, "test")]),
        # CR and CRLF end lines as LF does.
        (b"event: a\r\ndata: 1\r\n\r\ndata: 2\r\r", [SSEEvent("a", "1"), SSEEvent(None, "2")]),
        # The event type applies to one event only; retry and unknown fields are ignored.
        (
            b"event: ping\nretry: 10\nfoo: bar\ndata: {}\n\ndata: x\n\n",
            [SSEEvent("ping", "{}"), SSEEvent(None, "x")],
        ),
        # A block without data dispatches nothing (a comment-only keepalive).
        (b": keepalive\n\nevent: x\n\ndata: y\n\n", [SSEEvent(None, "y")]),
        # A leading byte order mark is not part of the first field name.
        (b"\xef\xbb\xbfdata: bom\n\n", [SSEEvent(None, "bom")]),
        # Tolerance beyond the spec: a final event with no blank line after it.
        (b"data: [DONE]\n", [SSEEvent(None, "[DONE]")]),
        (b"data: [DONE]", [SSEEvent(None, "[DONE]")]),
    ],
)
def test_decoder_follows_the_event_stream_rules(raw: bytes, expected: list[SSEEvent]) -> None:
    assert _decode(raw) == expected


def test_decoder_joins_a_crlf_split_across_chunks() -> None:
    # A CR ending one chunk and the LF opening the next are one line break, not two.
    assert _decode(b"data: a\r", b"\ndata: b\r", b"\n\r", b"\n") == [SSEEvent(None, "a\nb")]


_LINE_ENDS = st.sampled_from([b"\n", b"\r\n", b"\r"])
_TEXT = st.text(
    alphabet=st.characters(blacklist_characters="\r\n", blacklist_categories=("Cs",)), max_size=12
)


def _field(prefix: bytes) -> st.SearchStrategy[bytes]:
    return _TEXT.map(lambda value: prefix + value.encode())


_LINE = st.one_of(
    _field(b"data: "),
    _field(b"data:"),
    _TEXT.filter(str.strip).map(lambda value: b"event: " + value.encode()),
    _field(b":"),
    st.just(b"id: 7"),
    st.just(b""),
)
_STREAM = st.lists(st.tuples(_LINE, _LINE_ENDS), max_size=30).map(
    lambda parts: b"".join(line + end for line, end in parts)
)


@given(raw=_STREAM, cuts=st.lists(st.integers(min_value=0, max_value=400), max_size=12))
def test_any_chunking_yields_the_events_of_the_whole_stream(raw: bytes, cuts: list[int]) -> None:
    points = sorted({c for c in cuts if c <= len(raw)})
    chunks = [raw[a:b] for a, b in zip([0, *points], [*points, len(raw)], strict=True)]
    assert _decode(*chunks) == _decode(raw)


@given(raw=_STREAM)
def test_decoder_agrees_with_the_reference_reader(raw: bytes) -> None:
    # tests/support/contracts.parse_sse is a separate, line-replace implementation.
    reference = [SSEEvent(ev.event or None, ev.data) for ev in parse_sse(raw)]
    assert _decode(raw) == reference


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-(2**53), 2**53) | st.text(max_size=8),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner),
    max_leaves=8,
)


@given(
    name=st.none() | st.from_regex(r"[a-z_.]{1,20}", fullmatch=True),
    data=st.dictionaries(st.text(max_size=6), _JSON, max_size=4),
)
def test_encoded_json_events_decode_to_themselves(
    name: str | None, data: dict[str, object]
) -> None:
    [decoded] = _decode(encode_sse(OutboundEvent(name, data)))
    assert decoded.event == name
    assert orjson.loads(decoded.data) == data


@pytest.mark.parametrize(
    ("event", "wire"),
    [
        (OutboundEvent(None, "[DONE]"), b"data: [DONE]\n\n"),
        (OutboundEvent("ping", {"type": "ping"}), b'event: ping\ndata: {"type":"ping"}\n\n'),
        (OutboundEvent(None, "a\r\nb\nc"), b"data: a\ndata: b\ndata: c\n\n"),
    ],
)
def test_encoder_wire_form(event: OutboundEvent, wire: bytes) -> None:
    assert encode_sse(event) == wire


_HALF = MAX_EVENT_BYTES // 2


@pytest.mark.parametrize(
    ("chunks", "too_large"),
    [
        # One data line exactly at the bound, then one past it.
        ((b"data: " + b"x" * (MAX_EVENT_BYTES - 6) + b"\n\n",), False),
        ((b"data: " + b"x" * (MAX_EVENT_BYTES - 5) + b"\n\n",), True),
        # A line still unterminated counts, in any chunking.
        ((b"data: ", b"x" * MAX_EVENT_BYTES), True),
        # Data lines of one event add up; a blank line starts the count again.
        ((b"data: " + b"x" * _HALF + b"\n", b"data: " + b"x" * _HALF + b"\n\n"), True),
        ((b"data: " + b"x" * _HALF + b"\n\n", b"data: " + b"x" * _HALF + b"\n\n"), False),
    ],
    ids=["at-bound", "past-bound", "unterminated", "one-event", "two-events"],
)
def test_an_event_past_the_bound_is_refused(chunks: tuple[bytes, ...], too_large: bool) -> None:
    if too_large:
        with pytest.raises(EventTooLarge):
            _decode(*chunks)
    else:
        assert all(len(ev.data) <= MAX_EVENT_BYTES for ev in _decode(*chunks))
