# Learnings

Durable surprises from executing plans, grouped by the tool or subsystem they are about. One line each, with the date and the commit that found it.

## Python asyncio

- `asyncio.Server.wait_closed()` (Python 3.12+) also waits for open connections, so a loopback test server whose handler never returns hangs teardown; release the handler before closing — 2026-11-29, 699e158.
