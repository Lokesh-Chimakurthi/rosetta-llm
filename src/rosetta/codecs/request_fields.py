"""Which request fields have no place in the IR."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any


def untranslated(payload: Mapping[str, Any], translated: Collection[str]) -> tuple[str, ...]:
    """Names of the top-level fields a codec does not translate; a null field was not set."""
    return tuple(sorted(k for k, v in payload.items() if v is not None and k not in translated))
