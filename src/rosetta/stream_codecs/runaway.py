"""Abort a stream whose model has fallen into emitting whitespace in tool arguments.

Some OpenAI-compatible servers' constrained decoding loops on whitespace
between JSON tokens of a tool call's arguments until the output limit. The
run is counted outside JSON strings only: whitespace inside a string value
(the indentation of code a tool writes) is content, not a runaway.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass

from rosetta.ir.events import CanonicalStreamEvent, ErrorEvent, PartDeltaEvent
from rosetta.observability import request_log

# Pretty-printed arguments put a line break and indentation between tokens, so the
# bound sits far above any formatting (4 spaces, 63 levels deep); a runaway model
# loops on whitespace until its output limit, thousands of characters.
MAX_WHITESPACE_RUN = 256
RUNAWAY_MESSAGE = "upstream model produced runaway whitespace in tool arguments; stream aborted"

# JSON whitespace (RFC 8259 section 2); anything else outside a string ends a run.
_JSON_WHITESPACE = frozenset(" \t\n\r")
_STRING_SPECIAL = re.compile(r'["\\]')


@dataclass(slots=True)
class _Arguments:
    """Where one tool call's argument text stands, across its deltas."""

    in_string: bool = False
    escaped: bool = False
    run: int = 0

    def runs_away(self, text: str) -> bool:
        i, n = 0, len(text)
        while i < n:
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                    i += 1
                    continue
                special = _STRING_SPECIAL.search(text, i)
                if special is None:
                    return False
                i = special.end()
                if special.group() == "\\":
                    self.escaped = True
                else:
                    self.in_string = False
                continue
            ch = text[i]
            i += 1
            if ch in _JSON_WHITESPACE:
                self.run += 1
                if self.run > MAX_WHITESPACE_RUN:
                    return True
            elif ch == '"':
                self.run = 0
                self.in_string = True
            else:
                self.run = 0
        return False


async def abort_runaway_whitespace(
    events: AsyncGenerator[CanonicalStreamEvent],
) -> AsyncGenerator[CanonicalStreamEvent]:
    """`events` until more than MAX_WHITESPACE_RUN whitespace characters run outside
    a string in one tool call's arguments; then one ErrorEvent, and the end.

    Ending here stops reading the upstream, whose stream the pipeline closes.
    """
    arguments: dict[int, _Arguments] = {}
    async with aclosing(events) as source:
        async for event in source:
            if (
                isinstance(event, PartDeltaEvent)
                and event.delta_type == "json"
                and arguments.setdefault(event.index, _Arguments()).runs_away(event.text)
            ):
                request_log().error = "runaway_whitespace"
                yield ErrorEvent(status=502, message=RUNAWAY_MESSAGE)
                return
            yield event
