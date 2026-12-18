"""Properties every stream parser keeps, checked on every upstream fixture."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from rosetta.codecs.registry import STREAM_PARSE
from rosetta.config import Format
from rosetta.ir.events import CanonicalStreamEvent, PartStartEvent
from tests.support.upstream import load_fixture

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "sse"
_ALL = [
    pytest.param(fmt, path.stem, id=f"{fmt}-{path.stem}")
    for fmt in ("anthropic", "openai_chat", "openai_responses")
    for path in sorted((_FIXTURES / fmt).glob("*.sse"))
]


async def _parse(fmt: Format, raw: bytes) -> list[CanonicalStreamEvent]:
    async def chunks() -> AsyncIterator[bytes]:
        yield raw

    return [e async for e in STREAM_PARSE[fmt](chunks())]


@pytest.mark.parametrize(("fmt", "name"), _ALL)
async def test_every_part_gets_its_own_index(fmt: Format, name: str) -> None:
    starts = [
        e.index
        for e in await _parse(fmt, load_fixture(fmt, name))
        if isinstance(e, PartStartEvent)
    ]
    assert len(starts) == len(set(starts)), starts
