"""UpstreamClient contract: the seam every pipeline path and later plan relies on."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, MutableMapping
from typing import Any

import httpx2
import orjson
import pytest
from structlog.testing import capture_logs

from rosetta import __version__
from rosetta.app import create_app
from rosetta.config import Config
from rosetta.upstream import UpstreamClient, UpstreamError, UpstreamStatusError
from tests.support.upstream import FakeUpstream, build_client

_CONFIG: dict[str, Any] = {
    "providers": {
        "abc": {
            "format": "openai_chat",
            "base_url": "https://secret-host.test/v1",
            "api_key": "sk-up",
        },
    },
}


@pytest.fixture
def fake() -> FakeUpstream:
    return FakeUpstream()


@pytest.fixture
async def upstream(fake: FakeUpstream) -> AsyncIterator[UpstreamClient]:
    cfg = Config.model_validate(_CONFIG)
    fake.bind(cfg)
    client = UpstreamClient(cfg, transport=fake)
    await client.start()
    yield client
    await client.close()


async def test_stream_error_status_raises_on_enter_with_capped_body(
    upstream: UpstreamClient, fake: FakeUpstream
) -> None:
    fake.add_sse("abc", "/chat/completions", b"x" * (2 * 1024 * 1024), status=503)
    with pytest.raises(UpstreamStatusError) as info:
        async with upstream.stream("abc", "/chat/completions", b"{}", {}):
            pytest.fail("body must not be reachable for an error status")
    assert info.value.response.status == 503
    assert len(info.value.response.body) == 1024 * 1024


async def test_stream_requests_identity_encoding_and_identify_rosetta(
    upstream: UpstreamClient, fake: FakeUpstream
) -> None:
    fake.add_sse("abc", "/chat/completions", b"data: [DONE]\n\n")
    async with upstream.stream("abc", "/chat/completions", b"{}", {}) as stream:
        assert [chunk async for chunk in stream.iter_bytes()] == [b"data: [DONE]\n\n"]
    sent = fake.requests[-1].headers
    assert sent["accept-encoding"] == "identity"
    assert sent["user-agent"] == f"rosetta/{__version__}"


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (httpx2.ConnectError("connect to https://secret-host.test failed"), "connect"),
        (httpx2.ReadTimeout("read from secret-host.test timed out"), "timeout"),
        (httpx2.RemoteProtocolError("secret-host.test closed the connection"), "protocol"),
    ],
)
async def test_transport_failures_map_to_kind_without_leaking_host(
    upstream: UpstreamClient, fake: FakeUpstream, exc: Exception, kind: str
) -> None:
    fake.add_error("abc", "POST", "/chat/completions", exc)
    with pytest.raises(UpstreamError) as info:
        await upstream.post("abc", "/chat/completions", b"{}", {})
    assert info.value.kind == kind
    assert info.value.provider_key == "abc"
    assert "secret-host" not in str(info.value)


def test_transport_failure_reaches_client_as_502_without_host(fake: FakeUpstream) -> None:
    fake.add_error("abc", "POST", "/chat/completions", httpx2.ConnectError("secret-host.test"))
    with build_client(_CONFIG, fake) as c:
        r = c.post("/v1/chat/completions", json={"model": "abc/m1", "messages": []})
    assert r.status_code == 502
    assert "secret-host" not in r.text


def test_translated_stream_upstream_error_status_is_the_client_status(
    fake: FakeUpstream,
) -> None:
    fake.add_sse(
        "abc",
        "/chat/completions",
        b'{"error":{"message":"slow down"}}',
        status=429,
        headers={"retry-after": "7", "x-should-retry": "true"},
    )
    with (
        build_client(_CONFIG, fake) as c,
        c.stream(
            "POST",
            "/v1/messages",
            json={
                "model": "abc/m1",
                "max_tokens": 16,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as r,
    ):
        r.read()
    assert r.status_code == 429
    assert r.headers["content-type"] == "application/json"
    assert r.headers["retry-after"] == "7"
    assert r.headers["x-should-retry"] == "true"
    assert r.json() == {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "slow down"},
        "request_id": r.headers["x-request-id"],
    }
    assert fake.streams_closed == fake.streams_opened == 1


@pytest.mark.parametrize(
    ("fmt", "credential", "expected"),
    [
        ("openai_chat", {"api_key": "sk-up"}, {"authorization": "Bearer sk-up"}),
        ("anthropic", {"api_key": "sk-up"}, {"x-api-key": "sk-up"}),
        ("openai_chat", {}, {}),
        ("anthropic", {}, {}),
    ],
)
async def test_credential_header_is_sent_only_when_a_key_is_configured(
    fmt: str, credential: dict[str, str], expected: dict[str, str], fake: FakeUpstream
) -> None:
    provider = {"format": fmt, "base_url": "https://local.test/v1", **credential}
    cfg = Config.model_validate({"providers": {"local": provider}})
    fake.bind(cfg)
    fake.add_sse("local", "/messages", b"data: [DONE]\n\n")
    client = UpstreamClient(cfg, transport=fake)
    await client.start()
    try:
        async with client.stream("local", "/messages", b"{}", {}) as stream:
            _ = [chunk async for chunk in stream.iter_bytes()]
    finally:
        await client.close()
    sent = fake.requests[-1].headers
    assert {
        name: sent[name] for name in ("authorization", "x-api-key") if name in sent
    } == expected


@pytest.mark.parametrize(
    ("phases", "expected"),
    [
        ({"connect": 1, "read": 2}, {"connect": 1, "read": 2, "write": 2, "pool": 10}),
        (
            {"connect": 1, "read": 2, "write": 3, "pool": 4},
            {"connect": 1, "read": 2, "write": 3, "pool": 4},
        ),
    ],
)
async def test_configured_timeouts_reach_each_request(
    phases: dict[str, float], expected: dict[str, float], fake: FakeUpstream
) -> None:
    provider = {"format": "openai_chat", "base_url": "https://t.test/v1", "timeout": phases}
    cfg = Config.model_validate({"providers": {"t": provider}})
    fake.bind(cfg)
    fake.add_json("t", "POST", "/chat/completions", 200, {})
    client = UpstreamClient(cfg, transport=fake)
    await client.start()
    try:
        await client.post("t", "/chat/completions", b"{}", {})
    finally:
        await client.close()
    assert fake.requests[-1].timeout == expected


async def test_max_connections_and_pool_timeout_reach_the_network_pool() -> None:
    """With one connection allowed and held, the next request waits `pool` seconds, then fails."""
    accepted = 0
    first_arrived = asyncio.Event()
    release = asyncio.Event()

    async def hold(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal accepted
        accepted += 1
        await reader.readuntil(b"\r\n\r\n")
        first_arrived.set()
        await release.wait()  # hold the connection without answering
        writer.close()

    server = await asyncio.start_server(hold, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    provider = {
        "format": "openai_chat",
        "base_url": f"http://127.0.0.1:{port}/v1",
        "timeout": {"connect": 5, "read": 30, "pool": 0.05},
        "limits": {"max_connections": 1},
    }
    cfg = Config.model_validate({"providers": {"held": provider}})
    client = UpstreamClient(cfg)
    await client.start()
    first = asyncio.create_task(client.post("held", "/chat/completions", b"{}", {}))
    try:
        async with asyncio.timeout(5):
            await first_arrived.wait()
            with pytest.raises(UpstreamError) as info:
                await client.post("held", "/chat/completions", b"{}", {})
        assert info.value.kind == "timeout"
        assert accepted == 1
    finally:
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await first
        await client.close()
        release.set()
        server.close()
        # wait_closed also waits for open connections, so bound it.
        async with asyncio.timeout(5):
            await server.wait_closed()


@pytest.mark.parametrize(
    ("fmt", "extra", "name", "expected"),
    [
        ("openai_chat", {"authorization": "Bearer other"}, "authorization", "Bearer sk-up"),
        ("anthropic", {"X-Api-Key": "other"}, "x-api-key", "sk-up"),
        ("anthropic", {"Anthropic-Version": "2024-01-01"}, "anthropic-version", "2024-01-01"),
        ("openai_chat", {"User-Agent": "custom/1"}, "user-agent", "custom/1"),
    ],
)
async def test_credential_beats_extra_headers_beat_defaults_in_any_case(
    fmt: str, extra: dict[str, str], name: str, expected: str, fake: FakeUpstream
) -> None:
    provider = {"format": fmt, "base_url": "https://p.test/v1", "api_key": "sk-up"}
    cfg = Config.model_validate({"providers": {"p": {**provider, "extra_headers": extra}}})
    fake.bind(cfg)
    fake.add_json("p", "POST", "/messages", 200, {})
    client = UpstreamClient(cfg, transport=fake)
    await client.start()
    try:
        await client.post("p", "/messages", b"{}", {})
    finally:
        await client.close()
    # A header sent twice would arrive as one comma-joined value.
    assert fake.requests[-1].headers[name] == expected


@pytest.mark.parametrize(
    ("limits", "connections"),
    [
        ({}, 1),
        ({"max_keepalive_connections": 0}, 2),
        ({"keepalive_expiry": 0}, 2),
    ],
)
async def test_keepalive_limits_decide_whether_a_connection_is_reused(
    limits: dict[str, float], connections: int
) -> None:
    accepted = 0

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal accepted
        accepted += 1
        try:
            while True:
                await reader.readuntil(b"\r\n\r\n")
                await reader.readexactly(2)  # the b"{}" body
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    provider = {
        "format": "openai_chat",
        "base_url": f"http://127.0.0.1:{port}/v1",
        "limits": limits,
    }
    client = UpstreamClient(Config.model_validate({"providers": {"local": provider}}))
    await client.start()
    try:
        async with asyncio.timeout(5):
            for _ in range(2):
                assert (await client.post("local", "/chat/completions", b"{}", {})).status == 200
    finally:
        await client.close()
        server.close()
        async with asyncio.timeout(5):
            await server.wait_closed()
    assert accepted == connections


async def test_disabled_tls_verification_is_logged_at_startup(fake: FakeUpstream) -> None:
    providers = {
        "lax": {
            "format": "openai_chat",
            "base_url": "https://lax.test/v1",
            "tls": {"verify": False},
        },
        "strict": {"format": "openai_chat", "base_url": "https://strict.test/v1"},
    }
    client = UpstreamClient(Config.model_validate({"providers": providers}), transport=fake)
    with capture_logs() as logs:
        await client.start()
    await client.close()
    assert [(e["event"], e["providers"]) for e in logs] == [("tls_verification_disabled", ["lax"])]


async def test_hop_by_hop_and_credential_fields_are_never_forwarded_even_with_a_wildcard(
    fake: FakeUpstream,
) -> None:
    provider = {"format": "openai_chat", "base_url": "https://w.test/v1", "forward_headers": ["*"]}
    cfg = Config.model_validate({"providers": {"w": provider}})
    fake.bind(cfg)
    fake.add_json("w", "POST", "/chat/completions", 200, {})
    client = UpstreamClient(cfg, transport=fake)
    await client.start()
    inbound = {
        "Connection": "keep-alive, X-Hop",
        "x-hop": "per-connection",
        "expect": "100-continue",
        "cookie": "session=1",
        "authorization": "Bearer sk-proxy-client",
        "x-end-to-end": "kept",
    }
    try:
        await client.post("w", "/chat/completions", b"{}", inbound)
    finally:
        await client.close()
    sent = fake.requests[-1].headers
    watched = ("x-hop", "expect", "cookie", "authorization", "x-end-to-end")
    assert {name: sent.get(name) for name in watched} == {
        "x-hop": None,
        "expect": None,
        "cookie": None,
        "authorization": None,
        "x-end-to-end": "kept",
    }
    # httpx2 sets its own Connection; the client's never passes through.
    assert sent.get("connection") != "keep-alive, X-Hop"


# Responses, not Messages, for the translated case: the Anthropic ping wrapper
# reads the upstream ahead, which would close it however the relay ends.
@pytest.mark.parametrize(
    ("path", "request_body"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", {"input": "hi"}),
    ],
    ids=["passthrough", "translated"],
)
async def test_client_disconnect_mid_stream_closes_the_upstream_stream(
    path: str, request_body: dict[str, Any]
) -> None:
    """Passthrough and translated: a client gone mid-stream never leaves the upstream open."""
    cfg = Config.model_validate(_CONFIG)
    fake = FakeUpstream()
    fake.bind(cfg)
    fake.add_sse("abc", "/chat/completions", "text", chunk_size=16)
    upstream = UpstreamClient(cfg, transport=fake)
    await upstream.start()
    app = create_app(cfg, upstream=upstream)
    body = orjson.dumps({**request_body, "model": "abc/m1", "stream": True})
    pending = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive() -> dict[str, Any]:
        # After the body, the client is gone.
        return pending.pop(0) if pending else {"type": "http.disconnect"}

    sent: list[MutableMapping[str, Any]] = []

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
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
    try:
        await app(scope, receive, send)
    finally:
        await upstream.close()
    assert sent[0]["status"] == 200
    assert fake.streams_opened == fake.streams_closed == 1
