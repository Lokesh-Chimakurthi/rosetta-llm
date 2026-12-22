"""Request bodies as one format's client and another format's provider see them."""

from __future__ import annotations

from typing import Any

from rosetta.codecs.registry import PARSE_REQUEST, RENDER_REQUEST
from rosetta.codecs.target import RenderTarget
from rosetta.config import Format


def target(**settings: Any) -> RenderTarget:
    """A provider with default settings, keyed `up`."""
    return RenderTarget(provider_key="up", **settings)


def translate(
    source: Format, to: Format, body: dict[str, Any], **settings: Any
) -> tuple[dict[str, Any], set[str]]:
    """The `to` body a `source` request becomes, and the names of the fields it lost."""
    provider = target(**settings)
    rendered = RENDER_REQUEST[to](PARSE_REQUEST[source]({"model": "m", **body}), provider)
    return rendered, provider.dropped
