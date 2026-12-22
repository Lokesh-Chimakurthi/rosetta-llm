"""Model id → provider resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, assert_never

from rosetta.codecs.target import RenderTarget
from rosetta.config import Config, ModelConfig, ProviderConfig

CLAUDE_CODE_GW_PREFIX = "claude-code/"


@dataclass(frozen=True, slots=True)
class Route:
    """Where a model id is sent."""

    provider: ProviderConfig
    provider_key: str
    upstream_name: str
    # The `[models]` entry for this id; None when the config has none.
    model: ModelConfig | None
    # The id as the client sent it, and the `<provider>/<model>` it resolved to.
    requested_id: str
    canonical_id: str

    @property
    def forwards_cache_control(self) -> bool:
        """Whether translated requests keep their prompt-cache breakpoints.

        Native to Anthropic; on `openai_chat` per the model entry's
        `forward_cache_control`, else the provider's (default on); never on
        `openai_responses`, which has no field.
        """
        match self.provider.format:
            case "anthropic":
                return True
            case "openai_chat":
                if self.model is not None and self.model.forward_cache_control is not None:
                    return self.model.forward_cache_control
                return self.provider.forward_cache_control
            case "openai_responses":
                return False
            case unreachable:
                assert_never(unreachable)

    def render_target(self, *, session_id: str | None = None) -> RenderTarget:
        """What this route's request renderer needs to know about the provider."""
        model = self.model or ModelConfig()
        configured = {**self.provider.request_defaults, **model.request_defaults}.get("max_tokens")
        target = RenderTarget(
            provider_key=self.provider_key,
            supports=model.supports,
            max_output_tokens=model.max_output_tokens,
            prompt_cache=self.provider.caches_prompts,
            responses_store=self.provider.responses_store,
            session_id=session_id,
        )
        if isinstance(configured, int):
            target.default_max_tokens = configured
        elif model.max_output_tokens is not None:
            target.default_max_tokens = model.max_output_tokens
        return target

    def request_body(self, body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """The final upstream body of an inference call, and the keys `drop_params` removed.

        Precedence (top level only, right side wins): provider `request_defaults`, model `request_defaults`, the request, provider `request_overrides`, model `request_overrides`. Then every `drop_params` key of either is removed and recorded as `dropped_params`.
        """
        provider, model = self.provider, self.model
        merged = {
            **provider.request_defaults,
            **(model.request_defaults if model else {}),
            **body,
            **provider.request_overrides,
            **(model.request_overrides if model else {}),
        }
        drop = {*provider.drop_params, *(model.drop_params if model else ())}
        dropped = sorted(drop & merged.keys())
        return {key: value for key, value in merged.items() if key not in drop}, dropped


class ModelNotFound(ValueError):
    """No provider serves the requested model id; the message names the remedies."""


def _remedy(model_id: str) -> str:
    return (
        f"Model '{model_id}' does not resolve to a provider. Send '<provider>/<model>' with a "
        "provider from the config, add an [aliases] entry for it, or set default_provider "
        "to route bare model names"
    )


def resolve_model(model_id: str, config: Config) -> Route:
    """Resolve the model id a client sent to its provider, upstream name and `[models]` entry.

    Order: strip one leading `claude-code/`; an exact `[aliases]` key is replaced
    by its target; `<provider>/<model>` splits at the first `/`; a bare id
    without the `claude-code/` prefix goes to `default_provider`. Any model
    name is accepted for a known provider: the upstream decides whether it exists.

    Raises:
        ModelNotFound: no provider matches (the caller answers 404).
        ValueError: the id or its model name is empty (a malformed request).
    """
    requested_id = model_id
    gateway = model_id.startswith(CLAUDE_CODE_GW_PREFIX)
    if gateway:
        model_id = model_id.removeprefix(CLAUDE_CODE_GW_PREFIX)
    model_id = config.aliases.get(model_id, model_id)
    if not model_id:
        raise ValueError(f"Model id '{requested_id}' must be in format '<provider>/<model>'")
    if "/" not in model_id:
        # The model picker only lists `claude-code/<provider>/<model>`, so a
        # gateway id without a provider is never rerouted.
        if gateway:
            raise ModelNotFound(
                f"Model id '{requested_id}' has gateway prefix but no provider/model. "
                + _remedy(requested_id)
            )
        # Some clients (e.g. OpenAI Codex CLI) strip the provider prefix.
        if config.default_provider is None:
            raise ModelNotFound(
                f"Model id '{requested_id}' must be in format '<provider>/<model>'. "
                + _remedy(requested_id)
            )
        model_id = f"{config.default_provider}/{model_id}"
    provider_key, model_name = model_id.split("/", 1)
    if not model_name:
        raise ValueError(f"Model id '{requested_id}' must be in format '<provider>/<model>'")
    provider = config.providers.get(provider_key)
    if provider is None:
        raise ModelNotFound(f"Unknown provider '{provider_key}'. " + _remedy(requested_id))
    model = config.models.get(model_id)
    upstream_name = (model.upstream_name if model else None) or model_name
    return Route(provider, provider_key, upstream_name, model, requested_id, model_id)
