"""Shared test fixtures."""

from collections.abc import Iterator

import pytest

from tests.support.upstream import FakeUpstream


@pytest.fixture(autouse=True)
def _every_upstream_stream_is_closed() -> Iterator[None]:
    """No test may end with an upstream stream left open."""
    FakeUpstream.created.clear()
    yield
    leaked = [(f.streams_opened, f.streams_closed) for f in FakeUpstream.created]
    FakeUpstream.created.clear()
    assert all(opened == closed for opened, closed in leaked), (
        f"upstream streams (opened, closed) per FakeUpstream: {leaked}"
    )
