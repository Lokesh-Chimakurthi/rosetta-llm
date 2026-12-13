"""Model id resolution: gateway prefix, aliases, `<provider>/<model>`, default provider."""

from __future__ import annotations

import pytest

from rosetta.config import Config
from rosetta.routing import ModelNotFound, resolve_model

_CONFIG = Config.model_validate(
    {
        "default_provider": "openai",
        "providers": {
            "openai": {"format": "openai_responses", "base_url": "https://openai.test/v1"},
            "gw": {"format": "openai_chat", "base_url": "https://gw.test/v1"},
        },
        "models": {"gw/light": {"upstream_name": "vendor/light"}},
        "aliases": {"claude-haiku-4-5": "gw/light", "anthropic/claude-sonnet": "openai/gpt-5"},
    }
)


@pytest.mark.parametrize(
    ("requested", "provider", "canonical", "upstream"),
    [
        ("claude-code/openai/gpt-5", "openai", "openai/gpt-5", "gpt-5"),
        ("claude-haiku-4-5", "gw", "gw/light", "vendor/light"),
        ("claude-code/claude-haiku-4-5", "gw", "gw/light", "vendor/light"),
        ("anthropic/claude-sonnet", "openai", "openai/gpt-5", "gpt-5"),
        ("gpt-5-mini", "openai", "openai/gpt-5-mini", "gpt-5-mini"),
        ("gw/light", "gw", "gw/light", "vendor/light"),
        ("gw/org/model", "gw", "gw/org/model", "org/model"),
    ],
)
def test_resolution_order(requested: str, provider: str, canonical: str, upstream: str) -> None:
    route = resolve_model(requested, _CONFIG)
    assert (route.requested_id, route.provider_key, route.canonical_id, route.upstream_name) == (
        requested,
        provider,
        canonical,
        upstream,
    )
    assert route.provider is _CONFIG.providers[provider]
    assert route.model is _CONFIG.models.get(canonical)


@pytest.mark.parametrize("requested", ["ghost/gpt-5", "claude-code/ghost/gpt-5"])
def test_unknown_provider_prefix_is_never_rerouted_to_the_default(requested: str) -> None:
    with pytest.raises(ModelNotFound, match="Unknown provider 'ghost'"):
        resolve_model(requested, _CONFIG)
