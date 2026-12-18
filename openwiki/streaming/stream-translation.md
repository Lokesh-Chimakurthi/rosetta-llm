---
type: architecture-concept
title: Streaming Translation
description: How a translated stream runs from upstream SSE through the IR stream contract to the client's format, with keepalives and deterministic teardown.
tags: [streaming, sse, translation, keepalive, cancellation]
verified:
  - by: openwiki/0.5.0
    at: 2026-09-04T02:30:17.829Z
sources:
  - id: openwiki-source-05dd3552f31fbb4e671f95a6
    resource: repo://src/rosetta/pipeline.py
  - id: openwiki-source-2edcb99449bca3f4b80824d3
    resource: repo://src/rosetta/stream_codecs/anthropic.py
  - id: openwiki-source-a49989c20b885883c8cdca5e
    resource: repo://src/rosetta/stream_codecs/openai_chat.py
  - id: openwiki-source-883b15902209141cb2ca4110
    resource: repo://src/rosetta/stream_codecs/openai_responses.py
  - id: openwiki-source-5dfdd5645d86935ac47030b1
    resource: repo://src/rosetta/upstream.py
generated: { by: "opencode", at: "2026-09-04T02:30:17.829Z" }
---

# Streaming Translation

A translated stream is a chain of async generators, each closing the one below it when it ends, so bytes flow event by event with constant memory and a departed client closes the upstream at once. A passthrough stream (client and provider speak one format) relays the upstream bytes unchanged.

## The chain

`pipeline._translate` builds, for every translated stream:

1. `UpstreamStream.iter_bytes()` — the raw upstream body.
2. `STREAM_PARSE[provider]` — the provider's parser, reading events through `sse.sse_events` (the one WHATWG event-stream decoder: LF, CRLF and CR line endings, multi-line data, comments ignored) and emitting `CanonicalStreamEvent`s.
3. `runaway.abort_runaway_whitespace` — Chat and Responses upstreams only: more than 256 JSON whitespace characters in a row outside strings in one tool call's arguments end the stream with an `api_error`.
4. `terminal.ensure_terminal` — the stream contract (below).
5. `_usage_tap` — records the final usage and stop reason on the request log.
6. `STREAM_RENDER[client]` — the client's renderer: `render_events` yields `OutboundEvent`s, framed by `sse.encode_sse`.
7. `Review.stamp_stream` — Anthropic clients whose auto mode review Rosetta answers.
8. `keepalive.keepalive` — bytes on a quiet stream.
9. `_relay_stream` — maps transport failures to an in-stream error event and closes the upstream in its `finally`.

## The stream contract

`ensure_terminal` is the one home of the rules every renderer relies on: one `MessageStartEvent` first (synthesized with the requested model when the upstream starts otherwise); each part started once under an index never reused, deltas and stops only for open parts (others dropped and counted as `dropped_events`); upstream `MessageDeltaEvent`s merged (first non-null stop, last usage per field) into one delta followed by one `MessageStopEvent`, open parts stopped first; or an `ErrorEvent` last. A stream that ends without stop information ends in `api_error` "upstream stream ended before completion" — a stop reason is never fabricated.

## Parsers

- Each parser numbers parts from a per-stream counter. Chat alternates text, reasoning (`reasoning_content` or `reasoning`) and refusal as separate parts; a tool-call delta with an unseen `id` starts a new call even at an index another call holds, an `index` without id continues the call it last named, and a delta with neither continues the last call.
- The Responses parser maps each output item and content kind to a part, stopped only by `response.output_item.done`; a `.done` event's full text stands in when no delta carried it; a reasoning item's `encrypted_content` and `id` become a signature delta (`<encrypted>@<id>`).
- The Anthropic parser seeds usage from `message_start`, skips blocks the client cannot act on (server tools and their results), and turns `redacted_thinking` into reasoning signed with its `data`.
- Stop reasons go through `stop_reasons.py` and usage through `usage.py`, the same mappings the non-stream codecs use.

## Renderers

Renderers own outbound identity: Anthropic content-block indices, Chat `tool_calls[].index` and Responses `output_index` count from 0, Responses items get fresh ids, and the response id is the upstream's when known. Anthropic holds a block's signature until right before its stop and renders a refusal as text with stop reason `refusal`. Chat sends the usage chunk only for `stream_options.include_usage`, and a failed Chat stream ends with the error object, without `[DONE]`.

## Keepalive and teardown

- After `proxy.stream_keepalive_seconds` (15 s) without a chunk, the client gets `: keepalive`, or an Anthropic `ping` once `message_start` is out. The same stage wraps a passthrough stream whose auto mode review Rosetta answers, so the wait for verdicts gets keepalives too; the review reads events through `sse_events` and adds no pings of its own. A producer task fills a queue bounded at 64 entries; it is cancelled and awaited when the stream ends.
- There is no per-chunk disconnect polling. Under ASGI spec 2.3 Starlette cancels the relay when the client leaves; under 2.4 the response closes the relay when `send` fails. The relay's `finally` and the response's background task both close the upstream, idempotently.

## Representative tests

- `tests/stream_codecs/test_matrix.py` — every upstream fixture for every other client format, checked against the client's wire contract and hand-derived content.
- `tests/stream_codecs/test_terminal.py`, `test_parse.py`, `test_render.py`, `test_runaway.py`, `test_keepalive.py`, `test_teardown.py`, `tests/test_sse.py` — each stage's rules.
