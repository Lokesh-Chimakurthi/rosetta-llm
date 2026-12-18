"""Bytes on a quiet stream, so clients and proxies keep it open while the upstream thinks.

Claude Code aborts a stream that sends no bytes for 300 s, SSE comments and
pings included, and its event watchdog counts `ping` events
(https://code.claude.com/docs/en/llm-gateway-protocol#streaming).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass

from rosetta.observability import request_log
from rosetta.sse import OutboundEvent, encode_sse

KEEPALIVE_COMMENT = b": keepalive\n\n"
ANTHROPIC_PING = encode_sse(OutboundEvent("ping", {"type": "ping"}))
# Read-ahead the producer may hold before it waits for the consumer: backpressure.
QUEUE_SIZE = 64


@dataclass(frozen=True, slots=True)
class _Failed:
    error: Exception


async def keepalive(
    chunks: AsyncGenerator[bytes], *, interval_s: float, anthropic: bool
) -> AsyncGenerator[bytes]:
    """`chunks`, with a keepalive after each `interval_s` without one (0 disables).

    Before the first chunk the keepalive is the SSE comment `: keepalive`;
    after it, Anthropic clients get `event: ping` (an event their stream
    accepts once `message_start` is out) and the others the comment.

    A producer task reads `chunks` into a queue bounded at QUEUE_SIZE; this
    generator drains it without waiting while items are ready and waits with
    the timeout only when it is empty. The producer is cancelled and awaited,
    and `chunks` closed, whenever this generator ends.
    """
    if interval_s <= 0:
        async with aclosing(chunks) as source:
            async for chunk in source:
                yield chunk
        return

    rec = request_log()
    # None marks the end of `chunks`.
    queue: asyncio.Queue[bytes | _Failed | None] = asyncio.Queue(maxsize=QUEUE_SIZE)

    async def produce() -> None:
        try:
            async with aclosing(chunks) as source:
                async for chunk in source:
                    await queue.put(chunk)
        except Exception as exc:  # noqa: BLE001 - handed to the consumer, which raises it
            await queue.put(_Failed(exc))
            return
        await queue.put(None)

    producer = asyncio.create_task(produce())
    started = False
    try:
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                try:
                    async with asyncio.timeout(interval_s):
                        item = await queue.get()
                except TimeoutError:
                    rec.keepalives += 1
                    yield ANTHROPIC_PING if anthropic and started else KEEPALIVE_COMMENT
                    continue
            if item is None:
                return
            if isinstance(item, _Failed):
                raise item.error
            started = True
            yield item
    finally:
        producer.cancel()
        try:
            await producer
        except asyncio.CancelledError:
            # The producer's own cancellation is expected; this task's is not swallowed.
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
