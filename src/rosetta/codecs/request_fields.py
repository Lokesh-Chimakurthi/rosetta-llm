"""Rules for single request fields that more than one codec applies."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping
from typing import Any

from rosetta.codecs.target import RenderTarget
from rosetta.ir.request import CanonicalRequest

# The SDKs' field docs: Anthropic `metadata.user_id`, OpenAI `safety_identifier`.
_MAX_ANTHROPIC_USER_ID = 512
_MAX_SAFETY_IDENTIFIER = 128


def untranslated(
    payload: Mapping[str, Any],
    translated: Collection[str],
    nested: Mapping[str, Collection[str]] | None = None,
) -> tuple[str, ...]:
    """Names of the fields a codec does not translate; a null field was not set.

    `nested` maps a translated object field to the keys of it that are
    translated; its other keys are named `<field>.<key>`.
    """
    names = [k for k, v in payload.items() if v is not None and k not in translated]
    for field, known in (nested or {}).items():
        value = payload.get(field)
        if isinstance(value, dict):
            names += [f"{field}.{k}" for k, v in value.items() if v is not None and k not in known]
    return tuple(sorted(names))


def _user_id_field(ir: CanonicalRequest) -> str:
    return "metadata.user_id" if ir.source_format == "anthropic" else "user_id"


def prompt_cache_key(ir: CanonicalRequest, target: RenderTarget) -> str | None:
    """The client's key, else one per session or user.

    OpenAI routes requests with the same key to the same cache:
    https://developers.openai.com/api/docs/guides/prompt-caching
    """
    if ir.prompt_cache_key is not None or not target.prompt_cache:
        return ir.prompt_cache_key
    owner = target.session_id or ir.user_id
    # Hashed: the id may name a person or a device.
    return f"rosetta-{hashlib.sha256(owner.encode()).hexdigest()[:32]}" if owner else None


def anthropic_user_id(ir: CanonicalRequest, target: RenderTarget) -> str | None:
    if ir.user_id is not None and len(ir.user_id) > _MAX_ANTHROPIC_USER_ID:
        target.drop(_user_id_field(ir))
        return None
    return ir.user_id


def chat_safety_identifier(ir: CanonicalRequest, target: RenderTarget) -> str | None:
    """A Responses client's identifier; never an Anthropic client's.

    Claude Code sends `metadata.user_id` on every request, and Chat servers
    behind LiteLLM (Gemini, for one) answer an unknown `safety_identifier` with a 400.
    """
    if ir.user_id is not None and ir.source_format == "anthropic":
        target.drop(_user_id_field(ir))
        return None
    return ir.user_id


def responses_safety_identifier(ir: CanonicalRequest) -> str | None:
    """The user id, hashed when it is over OpenAI's limit.

    Claude Code's id is a JSON object of device, account and session ids that
    always is; the hash still tells users apart, and names none of them.
    """
    if ir.user_id is not None and len(ir.user_id) > _MAX_SAFETY_IDENTIFIER:
        return hashlib.sha256(ir.user_id.encode()).hexdigest()
    return ir.user_id
