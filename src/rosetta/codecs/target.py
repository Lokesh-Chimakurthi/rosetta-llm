"""What a request renderer knows about the provider it renders for."""

from __future__ import annotations

from dataclasses import dataclass, field

from rosetta.config import Capabilities


@dataclass(slots=True)
class RenderTarget:
    """The provider a translated request goes to, and what it could not be sent.

    A renderer reads the provider's settings here and calls `drop` for every
    request field it leaves out; the pipeline logs the names as `dropped_fields`.
    """

    # The provider's config key; client-facing messages name it.
    provider_key: str
    # The model's `supports` settings.
    supports: Capabilities = field(default_factory=Capabilities)
    # The model's `max_output_tokens` setting.
    max_output_tokens: int | None = None
    # The limit for APIs that require one when the client sets none.
    default_max_tokens: int = 4096
    # Whether to set up prompt caching the client did not (`prompt_cache`).
    prompt_cache: bool = False
    # Whether a Responses provider may store the response (`responses_store`).
    responses_store: bool = False
    # Claude Code's session, when the request names one.
    session_id: str | None = None
    dropped: set[str] = field(default_factory=set)

    def drop(self, *names: str) -> None:
        """Record fields the request had and the rendered body lacks: names only, never values."""
        self.dropped.update(names)
