# Learnings

Durable surprises from executing plans, grouped by the tool or subsystem they are about. One line each, with the date and the commit that found it.

## Python asyncio

- `asyncio.Server.wait_closed()` (Python 3.12+) also waits for open connections, so a loopback test server whose handler never returns hangs teardown; release the handler before closing — 2026-11-29, 699e158.

## Starlette / FastAPI

- An `Exception` handler runs inside Starlette's `ServerErrorMiddleware`, outside user middleware, so a 500 carries no `x-request-id` and the request-log contextvar is already reset — 2026-12-13, dc0f35f.

## httpx2

- A streamed response closes itself once its body is fully read, so a stream-leak check only discriminates when the consumer stops early (client disconnect) — 2026-12-13, bde20af.

## Rosetta streaming

- The Anthropic `wrap_with_ping` producer reads the upstream ahead of the consumer, so on `/v1/messages` a client disconnect still drains (and closes) the upstream stream; teardown tests use another inbound format — 2026-12-13, bde20af.
