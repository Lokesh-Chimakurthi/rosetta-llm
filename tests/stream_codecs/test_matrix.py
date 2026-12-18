"""Every upstream fixture, translated for every other client format, end to end.

Each case streams a fixture from FakeUpstream through the app, checks the
client's stream against that format's wire contract (`tests/support/contracts`),
then reads it back with a small independent reader and compares what the
client got (text, reasoning, refusal, tool calls, stop) with what the fixture
says, worked out by hand below. A pair failing today is a strict xfail naming
the plan task that fixes it, so a fixed pair fails until its marker goes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import orjson
import pytest

from rosetta.config import Format
from tests.support.contracts import (
    parse_sse,
    validate_anthropic_stream,
    validate_chat_error_stream,
    validate_chat_stream,
    validate_responses_stream,
)
from tests.support.upstream import FakeUpstream, build_client

type Stop = Literal["end_turn", "tool_use", "max_tokens", "refusal", "error"]

_PROVIDERS: dict[Format, tuple[str, str]] = {
    "anthropic": ("anth", "/messages"),
    "openai_chat": ("chat", "/chat/completions"),
    "openai_responses": ("resp", "/responses"),
}
_CONFIG: dict[str, Any] = {
    "providers": {
        key: {"format": fmt, "base_url": f"https://{key}.test/v1", "api_key": "k"}
        for fmt, (key, _) in _PROVIDERS.items()
    }
}
_HI = [{"role": "user", "content": "hi"}]


def _request(inbound: Format, model: str) -> tuple[str, dict[str, Any]]:
    if inbound == "anthropic":
        return "/v1/messages", {"model": model, "max_tokens": 64, "stream": True, "messages": _HI}
    if inbound == "openai_chat":
        return "/v1/chat/completions", {"model": model, "stream": True, "messages": _HI}
    return "/v1/responses", {"model": model, "stream": True, "input": "hi"}


@dataclass(frozen=True, slots=True)
class Expected:
    stop: Stop
    text: str = ""
    reasoning: str = ""
    refusal: str = ""
    tools: tuple[tuple[str, str], ...] = ()
    # (input tokens, cache reads and writes included; output tokens), where the fixture states them.
    usage: tuple[int, int] | None = None


_WEATHER_SF = ("get_weather", '{"location": "San Francisco, CA"}')
_WEATHER_PARIS = ("get_weather", '{"location": "Paris"}')

_CASES: dict[tuple[Format, str], Expected] = {
    ("anthropic", "text"): Expected("end_turn", text="Hello!", usage=(25, 15)),
    ("anthropic", "tool_call"): Expected(
        "tool_use",
        text="Okay, let's check the weather for San Francisco, CA:",
        tools=(_WEATHER_SF,),
        usage=(472, 89),
    ),
    ("anthropic", "tool_call_safeguards"): Expected(
        "tool_use",
        text="Okay, let's check the weather for San Francisco, CA:",
        tools=(_WEATHER_SF,),
        usage=(472, 89),
    ),
    ("anthropic", "reasoning"): Expected(
        "end_turn",
        text="The greatest common divisor of 1071 and 462 is **21**.",
        reasoning=(
            "I need to find the GCD of 1071 and 462 using the Euclidean algorithm.\n\n"
            "1071 = 2 \u00d7 462 + 147\n462 = 3 \u00d7 147 + 21\n147 = 7 \u00d7 21 + 0"
        ),
        usage=(40, 120),
    ),
    ("anthropic", "error_midstream"): Expected("error", text="Hel"),
    ("anthropic", "thinking_tool"): Expected(
        "tool_use",
        reasoning="The user wants the weather; call the tool.",
        tools=(_WEATHER_PARIS,),
        usage=(50, 60),
    ),
    # The server tool ran upstream: the client sees only the answer, never a call to make.
    ("anthropic", "server_tool"): Expected(
        "end_turn", text="It is sunny in Paris.", usage=(30, 40)
    ),
    ("anthropic", "cache_usage"): Expected("end_turn", text="Cached hello.", usage=(105, 4)),
    ("openai_chat", "text"): Expected("end_turn", text="Hello!", usage=(9, 3)),
    ("openai_chat", "tool_call"): Expected("tool_use", tools=(_WEATHER_SF,)),
    ("openai_chat", "reasoning"): Expected(
        "end_turn", text="9.8 is greater.", reasoning="9.11 vs 9.8: compare tenths, 1 < 8."
    ),
    ("openai_chat", "error_midstream"): Expected("error", text="Hel"),
    ("openai_chat", "reasoning_text_tool"): Expected(
        "tool_use",
        text="Checking the weather.",
        reasoning="The user wants the weather in Paris.",
        tools=(_WEATHER_PARIS,),
    ),
    ("openai_chat", "reasoning_field"): Expected(
        "end_turn", text="4", reasoning="Two plus two is four.", usage=(30, 10)
    ),
    ("openai_chat", "usage_on_finish"): Expected("end_turn", text="Hi there", usage=(12, 4)),
    ("openai_chat", "usage_after_finish"): Expected("end_turn", text="Done.", usage=(20, 6)),
    ("openai_chat", "no_done"): Expected("end_turn", text="No sentinel."),
    ("openai_chat", "crlf"): Expected("end_turn", text="Hello!", usage=(9, 3)),
    ("openai_chat", "tool_call_no_index"): Expected(
        "tool_use", tools=(_WEATHER_PARIS, ("get_time", '{"tz": "CET"}'))
    ),
    ("openai_responses", "text"): Expected("end_turn", text="Hi there!", usage=(37, 11)),
    ("openai_responses", "tool_call"): Expected("tool_use", tools=(_WEATHER_SF,), usage=(60, 18)),
    ("openai_responses", "reasoning"): Expected(
        "end_turn",
        text="9.8 is greater.",
        reasoning="Compare tenths: 1 < 8.",
        usage=(20, 30),
    ),
    ("openai_responses", "error_midstream"): Expected("error", text="Hel"),
    ("openai_responses", "reasoning_encrypted_tool"): Expected(
        "tool_use",
        reasoning="Need the weather tool.",
        tools=(_WEATHER_PARIS,),
        usage=(80, 25),
    ),
    ("openai_responses", "refusal"): Expected(
        "end_turn", refusal="I can't help with that.", usage=(14, 7)
    ),
    ("openai_responses", "incomplete"): Expected(
        "max_tokens", text="The answer is", usage=(15, 16)
    ),
    ("openai_responses", "failed"): Expected("error", text="Hel"),
}

# (upstream format, fixture, client format) -> the plan task whose change makes it pass.
_XFAIL: dict[tuple[Format, str, Format], str] = {
    ("openai_chat", "tool_call_no_index", "anthropic"): "0004 Task 8",
}


@dataclass(slots=True)
class Seen:
    """What a client reading the stream would end up with."""

    stop: Stop | None = None
    text: str = ""
    reasoning: str = ""
    refusal: str = ""
    tools: list[tuple[str, str]] = field(default_factory=list)
    usage: tuple[int, int] | None = None


def _read_anthropic(raw: bytes) -> Seen:
    seen = Seen()
    names: dict[int, str] = {}
    args: dict[int, str] = {}
    for ev in parse_sse(raw):
        data = orjson.loads(ev.data)
        kind = data["type"]
        if kind == "content_block_start" and data["content_block"]["type"] == "tool_use":
            names[data["index"]] = data["content_block"]["name"]
            args[data["index"]] = ""
        elif kind == "content_block_delta":
            delta = data["delta"]
            if delta["type"] == "text_delta":
                seen.text += delta["text"]
            elif delta["type"] == "thinking_delta":
                seen.reasoning += delta["thinking"]
            elif delta["type"] == "input_json_delta":
                args[data["index"]] += delta["partial_json"]
        elif kind == "message_delta":
            seen.stop = data["delta"]["stop_reason"]
            u = data["usage"]
            seen.usage = (
                u["input_tokens"]
                + (u.get("cache_read_input_tokens") or 0)
                + (u.get("cache_creation_input_tokens") or 0),
                u["output_tokens"],
            )
        elif kind == "error":
            seen.stop = "error"
    seen.tools = [(names[i], args[i]) for i in sorted(names)]
    return seen


_CHAT_STOP: dict[str, Stop] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def _read_chat(raw: bytes) -> Seen:
    seen = Seen()
    tools: dict[int, list[str]] = {}
    for ev in parse_sse(raw):
        if ev.data == "[DONE]":
            continue
        chunk = orjson.loads(ev.data)
        if "error" in chunk:
            seen.stop = "error"
            continue
        if chunk.get("usage"):
            seen.usage = (chunk["usage"]["prompt_tokens"], chunk["usage"]["completion_tokens"])
        for choice in chunk["choices"]:
            delta = choice.get("delta") or {}
            seen.text += delta.get("content") or ""
            seen.reasoning += delta.get("reasoning_content") or ""
            seen.refusal += delta.get("refusal") or ""
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                entry = tools.setdefault(tc["index"], ["", ""])
                entry[0] += fn.get("name") or ""
                entry[1] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                seen.stop = _CHAT_STOP[choice["finish_reason"]]
    seen.tools = [(name, args) for name, args in (tools[i] for i in sorted(tools))]
    return seen


def _read_responses(raw: bytes) -> Seen:
    seen = Seen()
    tools: dict[int, list[str]] = {}
    for ev in parse_sse(raw):
        if ev.data == "[DONE]":
            continue
        data = orjson.loads(ev.data)
        kind = data["type"]
        if kind == "response.output_text.delta":
            seen.text += data["delta"]
        elif kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            seen.reasoning += data["delta"]
        elif kind == "response.refusal.delta":
            seen.refusal += data["delta"]
        elif kind == "response.output_item.added" and data["item"]["type"] == "function_call":
            tools[data["output_index"]] = [data["item"]["name"], ""]
        elif kind == "response.function_call_arguments.delta":
            tools[data["output_index"]][1] += data["delta"]
        elif kind in ("response.completed", "response.incomplete"):
            usage = data["response"].get("usage") or {}
            seen.usage = (usage.get("input_tokens", 0), usage.get("output_tokens", 0))
            if kind == "response.incomplete":
                seen.stop = "max_tokens"
            else:
                seen.stop = "tool_use" if tools else "end_turn"
        elif kind in ("response.failed", "error"):
            seen.stop = "error"
    seen.tools = [(name, args) for name, args in (tools[i] for i in sorted(tools))]
    return seen


def _validator(inbound: Format, stop: Stop) -> Callable[[bytes], None]:
    if inbound == "anthropic":
        return validate_anthropic_stream
    if inbound == "openai_responses":
        return validate_responses_stream
    if stop == "error":
        return validate_chat_error_stream
    return lambda raw: validate_chat_stream(raw, include_usage=False)


def _as_client_sees(inbound: Format, expected: Expected) -> Expected:
    """The expectation in the client's terms.

    Anthropic has no refusal content: a refusal arrives as text with stop
    reason `refusal`. Chat clients get usage only when they ask for it.
    """
    if inbound == "anthropic" and expected.refusal:
        stop: Stop = "refusal" if expected.stop == "end_turn" else expected.stop
        return Expected(
            stop,
            text=expected.text + expected.refusal,
            reasoning=expected.reasoning,
            tools=expected.tools,
            usage=expected.usage,
        )
    if inbound == "openai_chat":
        return Expected(
            expected.stop,
            text=expected.text,
            reasoning=expected.reasoning,
            refusal=expected.refusal,
            tools=expected.tools,
        )
    return expected


_READERS: dict[Format, Callable[[bytes], Seen]] = {
    "anthropic": _read_anthropic,
    "openai_chat": _read_chat,
    "openai_responses": _read_responses,
}


def _params() -> list[Any]:
    params: list[Any] = []
    for (upstream, fixture), expected in _CASES.items():
        for inbound in _PROVIDERS:
            if inbound == upstream:
                continue
            reason = (
                "0006"
                if inbound == "openai_responses"
                else _XFAIL.get((upstream, fixture, inbound))
            )
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            params.append(
                pytest.param(
                    upstream,
                    fixture,
                    inbound,
                    expected,
                    marks=marks,
                    id=f"{upstream}-{fixture}->{inbound}",
                )
            )
    return params


@pytest.mark.parametrize(("upstream", "fixture", "inbound", "expected"), _params())
def test_translated_stream_is_valid_and_complete(
    upstream: Format, fixture: str, inbound: Format, expected: Expected
) -> None:
    provider_key, path = _PROVIDERS[upstream]
    fake = FakeUpstream()
    fake.add_sse(provider_key, path, fixture)
    endpoint, body = _request(inbound, f"{provider_key}/m")
    with build_client(_CONFIG, fake) as client, client.stream("POST", endpoint, json=body) as r:
        assert r.status_code == 200
        raw = b"".join(r.iter_bytes())

    _validator(inbound, expected.stop)(raw)
    want = _as_client_sees(inbound, expected)
    seen = _READERS[inbound](raw)
    assert seen.stop == want.stop
    assert seen.text == want.text
    assert seen.reasoning == want.reasoning
    assert seen.refusal == want.refusal
    assert [(n, orjson.loads(a)) for n, a in seen.tools] == [
        (n, orjson.loads(a)) for n, a in want.tools
    ]
    if want.usage is not None:
        assert seen.usage == want.usage


@pytest.mark.parametrize("include_usage", [True, False])
def test_chat_clients_get_the_usage_chunk_only_when_they_ask(include_usage: bool) -> None:
    fake = FakeUpstream()
    fake.add_sse("anth", "/messages", "text")
    _, body = _request("openai_chat", "anth/m")
    body["stream_options"] = {"include_usage": include_usage}
    with (
        build_client(_CONFIG, fake) as client,
        client.stream("POST", "/v1/chat/completions", json=body) as r,
    ):
        raw = b"".join(r.iter_bytes())

    validate_chat_stream(raw, include_usage=include_usage)
    chunks = [orjson.loads(ev.data) for ev in parse_sse(raw) if ev.data != "[DONE]"]
    with_usage = [c["usage"] for c in chunks if c.get("usage")]
    if include_usage:
        # anthropic/text.sse: input_tokens 25 in message_start, output_tokens 15 at the end.
        assert with_usage == [
            {
                "prompt_tokens": 25,
                "completion_tokens": 15,
                "total_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
        ]
    else:
        assert with_usage == []


def test_responses_reasoning_reaches_anthropic_clients_with_its_encrypted_content() -> None:
    fake = FakeUpstream()
    fake.add_sse("resp", "/responses", "reasoning_encrypted_tool")
    endpoint, body = _request("anthropic", "resp/m")
    with build_client(_CONFIG, fake) as client, client.stream("POST", endpoint, json=body) as r:
        raw = b"".join(r.iter_bytes())
    signatures = [
        data["delta"]["signature"]
        for ev in parse_sse(raw)
        if (data := orjson.loads(ev.data))["type"] == "content_block_delta"
        and data["delta"]["type"] == "signature_delta"
    ]
    # The fixture's reasoning item: encrypted_content then id, in the <encrypted>@<id> carrier.
    assert signatures == ["gAAAAABoENCRYPTEDREASONING01@rs_enc_01"]
