"""Prompt caching Rosetta sets up on translated requests that set up none themselves."""

from __future__ import annotations

from typing import Any

import pytest

from rosetta.config import Format
from tests.support.upstream import FakeUpstream, build_client

_PATHS: dict[Format, str] = {
    "anthropic": "/messages",
    "openai_chat": "/chat/completions",
    "openai_responses": "/responses",
}
_HI: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
_MARKED: list[dict[str, Any]] = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}],
    }
]
# sha256("sess-1") and sha256("u-1"), first 32 hex digits: `printf sess-1 | shasum -a 256`.
_SESSION_KEY = "rosetta-abe633f3a47a2758174eabe9160daf36"
_USER_KEY = "rosetta-a24a7f55f278dd49fb1f99c5507800cb"


def _sent(
    to: Format,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    **provider: Any,
) -> dict[str, Any]:
    """What a `to` provider receives for a Messages request, or a Chat one when it is Anthropic."""
    fake = FakeUpstream()
    # The request is what matters; the reply only has to end the exchange.
    fake.add_json("up", "POST", _PATHS[to], 500, {"error": {"message": "x"}})
    config = {"providers": {"up": {"format": to, "base_url": "https://up.test/v1", **provider}}}
    path = "/v1/chat/completions" if to == "anthropic" else "/v1/messages"
    with build_client(config, fake) as client:
        client.post(path, json={"model": "up/m", "max_tokens": 16, **body}, headers=headers)
    return fake.requests[-1].json()


@pytest.mark.parametrize(
    ("messages", "provider", "expected"),
    [
        (_HI, {}, {"type": "ephemeral"}),
        (_HI, {"prompt_cache": "off"}, None),
        # The client placed its own breakpoints.
        (_MARKED, {}, None),
    ],
)
def test_anthropic_caches_automatically_unless_the_client_set_breakpoints(
    messages: list[dict[str, Any]], provider: dict[str, Any], expected: dict[str, str] | None
) -> None:
    sent = _sent("anthropic", {"messages": messages}, **provider)
    assert sent.get("cache_control") == expected


@pytest.mark.parametrize(
    ("to", "provider", "headers", "metadata", "key"),
    [
        ("openai_responses", {}, {"x-claude-code-session-id": "sess-1"}, "u-1", _SESSION_KEY),
        ("openai_responses", {}, {}, "u-1", _USER_KEY),
        ("openai_responses", {}, {}, None, None),
        ("openai_responses", {"prompt_cache": "off"}, {}, "u-1", None),
        # Chat servers other than OpenAI often refuse the field, so there it is opt-in.
        ("openai_chat", {}, {"x-claude-code-session-id": "sess-1"}, "u-1", None),
        ("openai_chat", {"prompt_cache": "auto"}, {}, "u-1", _USER_KEY),
    ],
)
def test_openai_gets_one_cache_key_per_session_or_user(
    to: Format,
    provider: dict[str, Any],
    headers: dict[str, str],
    metadata: str | None,
    key: str | None,
) -> None:
    body: dict[str, Any] = {"messages": _HI}
    if metadata is not None:
        body["metadata"] = {"user_id": metadata}
    assert _sent(to, body, headers=headers, **provider).get("prompt_cache_key") == key
