"""Whether a JSON schema fits OpenAI's strict mode.

Both vendors have `strict`, but OpenAI answers a 400 unless every object lists
all its properties as required and allows no others; Anthropic lets properties
be optional: https://developers.openai.com/api/docs/guides/structured-outputs
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def fits_openai(schema: object) -> bool:
    if isinstance(schema, list):
        return all(fits_openai(item) for item in schema)
    if not isinstance(schema, dict):
        return True
    return _closed(schema) and all(fits_openai(value) for value in schema.values())


def _closed(schema: Mapping[str, Any]) -> bool:
    properties = schema.get("properties")
    if schema.get("type") != "object" and not isinstance(properties, dict):
        return True
    required = schema.get("required") or []
    return schema.get("additionalProperties") is False and set(properties or {}) == set(required)
