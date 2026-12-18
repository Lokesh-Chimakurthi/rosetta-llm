"""A client that leaves mid-stream closes the upstream stream, promptly and undrained.

Driven over raw ASGI so both ways a server reports a departed client are
covered: ASGI spec 2.3 (uvicorn) delivers `http.disconnect` from receive,
and Starlette cancels the response; spec 2.4 lets `send` raise OSError.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import MutableMapping
from typing import Any

import orjson
import pytest
from starlette.requests import ClientDisconnect

from rosetta.app import create_app
from rosetta.config import Config
from rosetta.upstream import UpstreamClient
from tests.support.upstream import FakeUpstream, load_fixture

_CONFIG: dict[str, Any] = {
    "providers": {
        "abc": {"format": "openai_chat", "base_url": "https://abc.test/v1", "api_key": "k"},
    },
}
_CHUNK = 64
# A full drain of the fixture takes about 1 s; the client is gone after the first
# body piece, so a stream closed undrained has served fewer pieces than it holds.
_DELAY_S = 0.05
# Fails a teardown that hangs instead of letting the test wait forever.
_HANG_GUARD_S = 10.0
_HI = [{"role": "user", "content": "hi"}]


def _scope(path: str, spec_version: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 7860),
    }


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize(
    ("path", "request_body"),
    [
        ("/v1/chat/completions", {"messages": _HI}),
        ("/v1/messages", {"max_tokens": 8, "messages": _HI}),
        ("/v1/responses", {"input": "hi"}),
    ],
    ids=["passthrough", "translated-anthropic", "translated-responses"],
)
async def test_a_departed_client_closes_the_upstream_stream(
    spec_version: str, path: str, request_body: dict[str, Any]
) -> None:
    cfg = Config.model_validate(_CONFIG)
    fake = FakeUpstream()
    fake.bind(cfg)
    fake.add_sse("abc", "/chat/completions", "text", chunk_size=_CHUNK, delay_s=_DELAY_S)
    total_chunks = -(-len(load_fixture("openai_chat", "text")) // _CHUNK)
    upstream = UpstreamClient(cfg, transport=fake)
    await upstream.start()
    app = create_app(cfg, upstream=upstream)
    body = orjson.dumps({**request_body, "model": "abc/m1", "stream": True})
    first_body_sent = asyncio.Event()
    pending = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive() -> dict[str, Any]:
        if pending:
            return pending.pop(0)
        if spec_version == "2.4":
            await asyncio.Event().wait()
        await first_body_sent.wait()
        return {"type": "http.disconnect"}

    statuses: list[int] = []

    async def send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])
        elif message["type"] == "http.response.body" and message.get("body"):
            if first_body_sent.is_set() and spec_version == "2.4":
                raise OSError("client gone")
            first_body_sent.set()

    try:
        async with asyncio.timeout(_HANG_GUARD_S):
            with contextlib.suppress(ClientDisconnect):
                await app(_scope(path, spec_version), receive, send)
        closed, served = fake.streams_closed, fake.chunks_served
    finally:
        await upstream.close()
    assert statuses == [200]
    assert closed == 1
    assert served < total_chunks
