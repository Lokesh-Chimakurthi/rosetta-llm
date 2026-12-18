# Learnings

Durable surprises from executing plans, grouped by the tool or subsystem they are about. One line each, with the date and the commit that found it.

## Python asyncio

- `asyncio.Server.wait_closed()` (Python 3.12+) also waits for open connections, so a loopback test server whose handler never returns hangs teardown; release the handler before closing — 2026-11-29, 699e158.

## Starlette / FastAPI

- Under ASGI spec 2.3 (uvicorn 0.55 reports 2.3) `StreamingResponse` cancels its body through an anyio task group on `http.disconnect`, and anyio re-cancels every await in a cancelled scope, so an `await` in the body's `finally` may not finish; the background task runs after the scope. Under 2.4 a failing `send` raises out of `async for` and leaves the body generator suspended until garbage collection — 2026-12-18, Task 9 of plan 0004.
- An `Exception` handler runs inside Starlette's `ServerErrorMiddleware`, outside user middleware, so a 500 carries no `x-request-id` and the request-log contextvar is already reset — 2026-12-13, dc0f35f.

## httpx2

- A streamed response closes itself once its body is fully read, so a stream-leak check only discriminates when the consumer stops early (client disconnect) — 2026-12-13, bde20af.

## Rosetta streaming

- A teardown test proves "closed undrained" only with chunks counted (`FakeUpstream.chunks_served`): a stream drained to its end closes itself, so `streams_closed` alone passes either way. A translated stream's first client byte waits for a complete upstream event, so time from the disconnect, not from the request — 2026-12-18, Task 9 of plan 0004.
