"""Structured output: Chat `response_format`, Responses `text.format`, Anthropic `output_config.format`.

Chat nests the schema under `json_schema`; Responses puts its fields beside
`type`. Anthropic's has only `type: json_schema` and `schema`:
https://platform.claude.com/docs/en/build-with-claude/structured-outputs
"""

from __future__ import annotations

from typing import Any

from rosetta.codecs.strict_schema import fits_openai
from rosetta.codecs.target import RenderTarget
from rosetta.ir.errors import UntranslatableRequest
from rosetta.ir.request import CanonicalRequest, ResponseFormat

# OpenAI requires a schema name; Anthropic's format has none.
_UNNAMED = "response"


def from_chat(value: object) -> ResponseFormat | None:
    if not isinstance(value, dict):
        return None
    if value.get("type") != "json_schema":
        return ResponseFormat.model_validate({"kind": value.get("type")})
    fields = value.get("json_schema")
    return _json_schema(fields if isinstance(fields, dict) else {})


def from_responses(value: object) -> ResponseFormat | None:
    if not isinstance(value, dict):
        return None
    if value.get("type") != "json_schema":
        return ResponseFormat.model_validate({"kind": value.get("type")})
    return _json_schema(value)


def from_anthropic(value: object) -> ResponseFormat | None:
    """Anthropic always enforces the schema; OpenAI can only when it fits its strict mode."""
    fmt = from_responses(value)
    if fmt is None or not fits_openai(fmt.json_schema):
        return fmt
    return fmt.model_copy(update={"strict": True})


def _json_schema(fields: dict[str, Any]) -> ResponseFormat:
    return ResponseFormat(
        kind="json_schema",
        name=fields.get("name"),
        description=fields.get("description"),
        json_schema=fields.get("schema"),
        strict=fields.get("strict"),
    )


def _openai_schema(fmt: ResponseFormat) -> dict[str, Any]:
    fields = {
        "name": fmt.name or _UNNAMED,
        "description": fmt.description,
        "schema": fmt.json_schema,
        "strict": fmt.strict,
    }
    return {k: v for k, v in fields.items() if v is not None}


def to_chat(fmt: ResponseFormat) -> dict[str, Any]:
    if fmt.kind != "json_schema":
        return {"type": fmt.kind}
    return {"type": "json_schema", "json_schema": _openai_schema(fmt)}


def to_responses(fmt: ResponseFormat) -> dict[str, Any]:
    if fmt.kind != "json_schema":
        return {"type": fmt.kind}
    return {"type": "json_schema", **_openai_schema(fmt)}


def to_anthropic(ir: CanonicalRequest, target: RenderTarget) -> dict[str, Any] | None:
    """`output_config.format`, or None for plain text, Anthropic's default.

    Raises:
        UntranslatableRequest: `json_object`: Anthropic has no schemaless JSON mode, and
            answering without one would hand the client text it cannot parse.
    """
    fmt = ir.response_format
    if fmt is None or fmt.kind == "text":
        return None
    if fmt.kind == "json_object":
        raise UntranslatableRequest(
            "response_format json_object is not supported by provider "
            f"'{target.provider_key}'; use json_schema",
            param="text.format" if ir.source_format == "openai_responses" else "response_format",
        )
    return {"type": "json_schema", "schema": fmt.json_schema or {}}
