"""Configuration: the TOML file, its validation, and the deprecated JSON layout.

`load_config` reads `config.toml` (or a legacy `config.json`, converted into
the same `Config`). Every table rejects unknown keys; secrets resolve from
the environment at load time and never appear in `repr` or error messages.
"""

from __future__ import annotations

import json
import os
import ssl
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import structlog
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    SecretStr,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    model_validator,
)

Format = Literal["openai_chat", "openai_responses", "anthropic"]
LogLevel = Literal["debug", "info", "warning", "error"]
# Reasoning effort, lowest first: OpenAI's and Anthropic's levels together.
type EffortLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
type SamplingParam = Literal["temperature", "top_p", "top_k", "seed"]
# Who answers Claude Code's auto mode review for an `anthropic` provider.
AutoModeReview = Literal["upstream", "rosetta"]

# Named by the layout's major version: a breaking layout change gets a new
# file, so the URL already in users' configs keeps describing their layout.
SCHEMA_FILE = "config.v2.schema.json"
SCHEMA_URL = f"https://raw.githubusercontent.com/Lokesh-Chimakurthi/rosetta-llm/main/{SCHEMA_FILE}"
_MIGRATION_DOCS = "https://github.com/Lokesh-Chimakurthi/rosetta-llm#migrating-from-json"
_CONFIG_DIR = Path(".rosetta-llm")
# `claude-code/` is the model-picker prefix routing strips before it splits ids.
_RESERVED_PROVIDER_KEYS = frozenset({"claude-code"})

ProviderKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+$")]
ModelId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+/.+$")]
EnvVarName = Annotated[str, StringConstraints(min_length=1)]
# An RFC 9110 field name, optionally ending in `*` for a prefix match; `*` alone matches all.
HeaderPattern = Annotated[str, StringConstraints(pattern=r"^([!#$%&'+.^_`|~0-9A-Za-z-]+\*?|\*)$")]


def _relative_to_config(path: Path, info: ValidationInfo) -> Path:
    path = path.expanduser()
    config_dir = (info.context or {}).get("config_dir")
    return config_dir / path if config_dir is not None and not path.is_absolute() else path


def _http_url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(
            "must be an http:// or https:// URL with a host, e.g. https://api.openai.com/v1"
        )
    return value


HttpUrl = Annotated[str, AfterValidator(_http_url), Field(json_schema_extra={"format": "uri"})]

# A file the config names; a relative path is relative to the config file.
# strict=False: TOML has no path type, so a string is the only way to write one.
ConfigPath = Annotated[Path, Field(strict=False), AfterValidator(_relative_to_config)]


# Never forwarded, whatever `forward_headers` says (upstream.py applies it):
# credentials, cookies, fields the client computes for its own request, and
# RFC 9110 §7.6.1 hop-by-hop fields.
NEVER_FORWARDED = frozenset(
    {
        "authorization",
        "x-api-key",
        "proxy-authorization",
        "cookie",
        "host",
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "accept-encoding",
        # 100-continue is negotiated per connection; the client never asks for it.
        "expect",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
    }
)


class ConfigError(Exception):
    """The config file cannot be parsed or is invalid; the message says where and why."""


class _Table(BaseModel):
    # strict: no coercion ("yes" is not true, "600" is not 600 — the YAML
    # pitfall TOML was chosen to avoid). hide_input_in_errors: a failing
    # table's input holds literal secrets.
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"environment variable {name} is not set or is empty")
    return value


class Capabilities(_Table):
    tools: bool = True
    vision: bool = True
    thinking: bool = True
    structured_output: bool = True
    # System messages after the conversation has started. Some models refuse them (Claude
    # Opus 4.7 and Sonnet 5, chat templates that want the system message first); false
    # moves them to the start.
    mid_conversation_system: bool = True
    # The efforts the model accepts; any other is sent as the nearest of these. None: as the
    # client sent it, but `max` as `xhigh` to OpenAI formats, where many models lack `max`.
    effort_levels: Annotated[list[EffortLevel], Field(min_length=1)] | None = None
    # `anthropic` only. false for Claude 4.5 and older, which think to a token budget.
    adaptive_thinking: bool = True
    # The sampling parameters the model accepts; the others are not sent to it.
    sampling_params: list[SamplingParam] = Field(
        default_factory=lambda: ["temperature", "top_p", "top_k", "seed"]
    )


# Rosetta owns these, or a request without them is not a request.
_RESERVED_PARAMS = frozenset({"model", "stream"})
_UNDROPPABLE_PARAMS = _RESERVED_PARAMS | {"messages", "input"}


class _RequestParams(_Table):
    """Top-level fields merged into, or removed from, the upstream request body.

    `pipeline._with_request_params` applies them and states the precedence.
    """

    request_defaults: dict[str, JsonValue] = Field(default_factory=dict)
    request_overrides: dict[str, JsonValue] = Field(default_factory=dict)
    drop_params: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_params(self) -> _RequestParams:
        problems = [
            f"{table} cannot set {key!r}"
            for table in ("request_defaults", "request_overrides")
            for key in sorted(_RESERVED_PARAMS & getattr(self, table).keys())
        ]
        problems += [
            f"drop_params cannot drop {key!r}"
            for key in sorted(_UNDROPPABLE_PARAMS & set(self.drop_params))
        ]
        problems += [
            f"drop_params removes {key!r}, which {table} sets; remove one"
            for table in ("request_defaults", "request_overrides")
            for key in sorted(set(self.drop_params) & getattr(self, table).keys())
        ]
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ModelConfig(_RequestParams):
    """Settings for one model, keyed `"<provider>/<model>"` under `[models]`."""

    upstream_name: Annotated[str, StringConstraints(min_length=1)] | None = None
    supports: Capabilities = Field(default_factory=Capabilities)
    # The most output tokens the model can write. Translated requests asking for more get
    # this; Anthropic, which requires a limit, gets it when the client sets none.
    max_output_tokens: int | None = Field(default=None, ge=1)
    # `openai_chat` only; None inherits the provider's `forward_cache_control`.
    forward_cache_control: bool | None = None


class TimeoutConfig(_Table):
    """Seconds per phase of an upstream request."""

    connect: float = Field(default=30.0, gt=0)
    read: float = Field(default=600.0, gt=0)
    # None follows `read`: a large request body uploads at the pace the
    # upstream reads it.
    write: float | None = Field(default=None, gt=0)
    # Wait for a free connection when `limits.max_connections` are all busy.
    pool: float = Field(default=10.0, gt=0)

    @property
    def effective_write(self) -> float:
        return self.read if self.write is None else self.write


class LimitsConfig(_Table):
    """Connection pool of one provider."""

    max_connections: int = Field(default=100, ge=1)
    max_keepalive_connections: int = Field(default=20, ge=0)
    keepalive_expiry: float = Field(default=5.0, ge=0)


class TlsConfig(_Table):
    """How one provider's certificate is verified."""

    # false accepts any certificate, so anyone on the path can read the traffic.
    verify: bool = True
    # A PEM bundle that replaces the system trust store (as SSL_CERT_FILE does);
    # include public roots in it if the provider needs them.
    ca_bundle: ConfigPath | None = None

    @model_validator(mode="after")
    def _check_bundle(self) -> TlsConfig:
        path = self.ca_bundle
        if path is None:
            return self
        if not self.verify:
            raise ValueError("ca_bundle has no effect with verify = false; remove one")
        if not path.is_file():
            raise ValueError(f"ca_bundle {path} is not a file")
        try:
            ssl.create_default_context(cafile=path)
        except (ssl.SSLError, OSError) as exc:
            raise ValueError(f"ca_bundle {path} is not a readable PEM bundle: {exc}") from exc
        return self


class ProviderConfig(_RequestParams):
    format: Format
    base_url: HttpUrl
    api_key: Annotated[SecretStr, Field(min_length=1)] | None = None
    api_key_env: EnvVarName | None = None
    # Values are secret-typed: a gateway key often rides a header of its own name.
    extra_headers: dict[str, SecretStr] = Field(default_factory=dict)
    # Header name -> environment variable holding its (secret) value.
    extra_headers_env: dict[str, EnvVarName] = Field(default_factory=dict)
    # Inbound request headers sent on; None means `["anthropic-*"]` for
    # `anthropic` providers and none otherwise. Case-insensitive.
    forward_headers: list[HeaderPattern] | None = None
    # List the upstream's models on /v1/models; `[models]` entries still configure them.
    discover: bool = False
    timeout: TimeoutConfig = Field(default_factory=TimeoutConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    tls: TlsConfig = Field(default_factory=TlsConfig)
    # `openai_chat` only: send prompt-cache breakpoints as `cache_control`, the
    # extension LiteLLM and OpenRouter accept for Anthropic-backed models.
    # Opt a model out where its upstream rejects the field (strict Chat
    # servers) or fails on it (LiteLLM's Gemini route answers 404).
    forward_cache_control: bool = True
    # `openai_responses` only: whether the provider may store translated responses. The
    # clients of other formats cannot refer to a stored response, so nothing needs it.
    responses_store: bool = False
    # Caching a translated request the client set no breakpoints on: Anthropic's automatic
    # caching, or a `prompt_cache_key` for OpenAI formats. None is `auto`, but `off` for
    # `openai_chat`, where servers other than OpenAI often refuse the key.
    prompt_cache: Literal["auto", "off"] | None = None
    # `rosetta` for Anthropic-format providers that cannot review tool calls
    # themselves; other formats are always reviewed by Rosetta.
    auto_mode_review: AutoModeReview = "upstream"

    _credential: str | None = PrivateAttr(default=None)
    _env_headers: dict[str, str] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check_format_options(self) -> ProviderConfig:
        if self.auto_mode_review == "rosetta" and self.format != "anthropic":
            raise ValueError(
                "auto_mode_review applies only to 'anthropic' providers; "
                "Rosetta always reviews tool calls for other formats"
            )
        if self.format != "openai_chat" and "forward_cache_control" in self.model_fields_set:
            raise ValueError(
                "forward_cache_control applies only to 'openai_chat' providers; remove it "
                "(anthropic providers always forward cache_control, openai_responses has "
                "no such field)"
            )
        if self.responses_store and self.format != "openai_responses":
            raise ValueError(
                "responses_store applies only to 'openai_responses' providers; remove it"
            )
        return self

    @model_validator(mode="after")
    def _check_forward_headers(self) -> ProviderConfig:
        never = sorted(
            pattern
            for pattern in self.forward_headers or ()
            if not pattern.endswith("*") and pattern.lower() in NEVER_FORWARDED
        )
        if never:
            raise ValueError(
                f"forward_headers: {never} are never forwarded (credentials, cookies, fields "
                "the client computes, hop-by-hop fields); remove them"
            )
        return self

    @model_validator(mode="after")
    def _resolve_secrets(self) -> ProviderConfig:
        if self.api_key is not None and self.api_key_env is not None:
            raise ValueError("set api_key or api_key_env, not both")
        if self.api_key is not None:
            self._credential = self.api_key.get_secret_value()
        elif self.api_key_env is not None:
            self._credential = _require_env(self.api_key_env)
        both = sorted(self.extra_headers_env.keys() & self.extra_headers.keys())
        if both:
            raise ValueError(
                f"header '{both[0]}' is in both extra_headers and extra_headers_env; pick one"
            )
        self._env_headers = {h: _require_env(v) for h, v in self.extra_headers_env.items()}
        return self

    @property
    def forward_header_patterns(self) -> tuple[str, ...]:
        """Lower-cased `forward_headers`, or the format's default."""
        if self.forward_headers is None:
            return ("anthropic-*",) if self.format == "anthropic" else ()
        return tuple(pattern.lower() for pattern in self.forward_headers)

    @property
    def caches_prompts(self) -> bool:
        """`prompt_cache`, or the format's default."""
        if self.prompt_cache is None:
            return self.format != "openai_chat"
        return self.prompt_cache == "auto"

    @property
    def credential(self) -> str | None:
        """The upstream API key; None sends no credential header (local servers)."""
        return self._credential

    @property
    def headers(self) -> dict[str, str]:
        """`extra_headers` plus the resolved `extra_headers_env` values."""
        literal = {name: value.get_secret_value() for name, value in self.extra_headers.items()}
        return {**literal, **self._env_headers}


class ProxyConfig(_Table):
    api_keys: list[Annotated[SecretStr, Field(min_length=1)]] = Field(default_factory=list)
    api_keys_env: list[EnvVarName] = Field(default_factory=list)
    # Serving without keys on a non-loopback host is refused unless this is set.
    allow_unauthenticated: bool = False
    # Honour X-Forwarded-For/-Proto only from `forwarded_allow_ips`.
    trust_proxy_headers: bool = False
    forwarded_allow_ips: str = "127.0.0.1"
    # Anthropic's Messages ceiling is 32 MB; larger bodies are a 413 before parsing.
    max_request_bytes: int = Field(default=33_554_432, gt=0)
    # Seconds of silence on a translated stream before a keepalive is sent; 0 sends none.
    # Claude Code gives up on a stream silent for 300 s, so a longer interval never helps.
    stream_keepalive_seconds: float = Field(default=15.0, ge=0, le=300)

    _resolved: frozenset[str] = PrivateAttr(default=frozenset())

    @model_validator(mode="after")
    def _resolve_keys(self) -> ProxyConfig:
        literal = {key.get_secret_value() for key in self.api_keys}
        self._resolved = frozenset(literal | {_require_env(name) for name in self.api_keys_env})
        return self

    @property
    def resolved_api_keys(self) -> frozenset[str]:
        """Keys a client may send: `api_keys` plus the values of `api_keys_env`."""
        return self._resolved


class AutoModeConfig(_Table):
    """How Rosetta answers Claude Code's auto mode review (`safeguards`)."""

    classifier_model: str = Field(min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    max_output_tokens: int = Field(default=4096, ge=1)
    builtin_rules: Literal["claude_cli", "none"] = "claude_cli"
    claude_cli: str = Field(default="claude", min_length=1)
    instructions_file: ConfigPath | None = None


class Config(_Table):
    model_config = ConfigDict(
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"}
    )

    host: str = "127.0.0.1"
    port: int = Field(default=7860, ge=1, le=65535)
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)
    log_level: LogLevel = "info"
    # Also log request_completed (status, latency, tokens) for every request.
    log_completed: bool = False
    # At debug only: add headers (credentials redacted) / bodies (capped) to
    # request_started, upstream_request and upstream_response.
    log_headers: bool = False
    log_bodies: bool = False
    # Provider for bare model names (no `<provider>/` prefix).
    default_provider: ProviderKey | None = None
    # additionalProperties: editors flag a key the pattern rejects.
    providers: dict[ProviderKey, ProviderConfig] = Field(
        default_factory=dict, json_schema_extra={"additionalProperties": False}
    )
    # Keyed by the id clients send, `"<provider>/<model>"`.
    models: dict[ModelId, ModelConfig] = Field(
        default_factory=dict, json_schema_extra={"additionalProperties": False}
    )
    # Model id a client sends -> the `"<provider>/<model>"` it means.
    aliases: dict[Annotated[str, StringConstraints(min_length=1)], ModelId] = Field(
        default_factory=dict
    )
    auto_mode: AutoModeConfig | None = None

    @model_validator(mode="after")
    def _check_references(self) -> Config:
        problems: list[str] = []
        reserved = sorted(_RESERVED_PROVIDER_KEYS & self.providers.keys())
        if reserved:
            problems.append(f"provider key {reserved[0]!r} is reserved")
        if self.default_provider is not None and self.default_provider not in self.providers:
            problems.append(
                f"default_provider {self.default_provider!r} is not declared in providers"
            )
        for model_id, model in self.models.items():
            provider = self.providers.get(_provider_key(model_id))
            if provider is None:
                problems.append(f"models.{model_id!r}: no provider {_provider_key(model_id)!r}")
            elif model.forward_cache_control is not None and provider.format != "openai_chat":
                problems.append(
                    f"models.{model_id!r}: forward_cache_control applies only to "
                    "'openai_chat' providers"
                )
        for alias, target in self.aliases.items():
            if _provider_key(target) not in self.providers:
                problems.append(f"aliases.{alias!r}: no provider {_provider_key(target)!r}")
            if target in self.aliases:
                problems.append(f"aliases.{alias!r}: target {target!r} is itself an alias")
        if self.auto_mode is None:
            reviewing = [k for k, p in self.providers.items() if p.auto_mode_review == "rosetta"]
            if reviewing:
                problems.append(
                    f"providers {reviewing} set auto_mode_review to 'rosetta', "
                    "which needs auto_mode.classifier_model"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def provider_models(self, provider_key: str) -> dict[str, ModelConfig]:
        """The `[models]` entries of one provider, keyed by model name."""
        prefix = f"{provider_key}/"
        return {
            model_id.removeprefix(prefix): model
            for model_id, model in self.models.items()
            if model_id.startswith(prefix)
        }


def _provider_key(model_id: str) -> str:
    return model_id.split("/", 1)[0]


def resolve_config_path(cli_path: str | None) -> Path:
    """Which config file to read.

    Precedence: `--config` > `ROSETTA_CONFIG` > `~/.rosetta-llm/config.toml` >
    `~/.rosetta-llm/config.json` (deprecated). With neither home file present
    the TOML path is returned, so a missing-file error names the current layout.
    """
    explicit = cli_path or os.environ.get("ROSETTA_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    home = Path.home() / _CONFIG_DIR
    toml_path, json_path = home / "config.toml", home / "config.json"
    if not toml_path.exists() and json_path.exists():
        return json_path
    return toml_path


def load_config(path: Path) -> Config:
    """Read and validate a config file.

    `.toml` is the format; `.json`/`.jsonc` is the deprecated layout, converted
    into the same `Config` with a startup warning.

    Raises:
        OSError: the file cannot be read (`FileNotFoundError` when missing).
        ConfigError: the file does not parse or does not validate; the message
            names each failing key by its dotted path.
    """
    match path.suffix:
        case ".toml":
            with path.open("rb") as file:
                try:
                    data: object = tomllib.load(file)
                except tomllib.TOMLDecodeError as exc:
                    raise ConfigError(f"not valid TOML: {exc}") from exc
        case ".json" | ".jsonc":
            data = _load_legacy_json(path)
        case _:
            raise ConfigError(f"unsupported config file type {path.suffix!r}; use .toml")
    try:
        return Config.model_validate(data, context={"config_dir": path.resolve().parent})
    except ValidationError as exc:
        message = _describe(exc)
        if path.suffix != ".toml":
            # The JSON was converted first, so the paths are TOML ones.
            message += (
                "\n  (paths name the TOML layout this JSON converts to: a model listed under "
                f'providers.<p>.models is models."<p>/<id>"; see {_MIGRATION_DOCS})'
            )
        raise ConfigError(message) from exc


def json_schema() -> str:
    """The JSON Schema of the TOML layout, as committed in `SCHEMA_FILE`."""
    return json.dumps(Config.model_json_schema(), indent=2, sort_keys=True) + "\n"


def _describe(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors(include_url=False, include_input=False):
        where = _dotted(error["loc"]) or "(top level)"
        # A validator's ValueError reads better without pydantic's "Value error, " prefix.
        ctx = error.get("ctx") or {}
        message = str(ctx["error"]) if error["type"] == "value_error" else error["msg"]
        lines.append(f"  {where}: {message}")
    return "\n".join(lines)


def _dotted(loc: tuple[int | str, ...]) -> str:
    parts: list[str] = []
    for part in loc:
        if isinstance(part, int):
            parts.append(f"[{part}]")
        elif part == "[key]":
            parts.append(" (key)")
        elif part.replace("_", "").replace("-", "").isalnum():
            parts.append(f".{part}" if parts else part)
        else:
            parts.append(f'."{part}"' if parts else f'"{part}"')
    return "".join(parts)


def _load_legacy_json(path: Path) -> object:
    # Whole-line `//` comments only, as the v1 example file used.
    text = "\n".join(
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith("//")
    )
    try:
        data: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"not valid JSON: {exc}") from exc
    # structlog directly: observability imports this module.
    log = structlog.get_logger()
    log.warning(
        "config_deprecated", path=str(path), remedy=f"convert it to TOML: {_MIGRATION_DOCS}"
    )
    converted, ignored = _convert_legacy(data)
    for field, where in ignored.items():
        if where:
            log.warning(
                "config_field_ignored", field=field, where=where, reason=_IGNORED_V1[field]
            )
    return converted


# v1 fields that never changed behaviour; the converter drops them.
_IGNORED_V1 = {
    "models_ttl_seconds": "discovered models refresh on a fixed interval",
    "thinking_budget_default": "nothing read it",
}


def _convert_legacy(data: object) -> tuple[object, dict[str, list[str]]]:
    """The v1 JSON layout as v2 data, and where each `_IGNORED_V1` field was dropped.

    v1 listed models per provider (`"models": ["*", {"id": ...}]`); v2 keeps
    them in one top-level table keyed `"<provider>/<model>"`.
    """
    ignored: dict[str, list[str]] = {field: [] for field in _IGNORED_V1}
    if not isinstance(data, dict):
        return data, ignored
    converted: dict[str, Any] = dict(data)
    if "models" in converted:
        raise ConfigError("models: a top-level [models] table is TOML-only; convert the file")
    providers = converted.get("providers")
    if not isinstance(providers, dict):
        return converted, ignored
    models: dict[str, Any] = {}
    new_providers: dict[str, Any] = {}
    for key, provider in providers.items():
        if not isinstance(provider, dict):
            new_providers[key] = provider
            continue
        provider = dict(provider)
        if provider.pop("models_ttl_seconds", None) is not None:
            ignored["models_ttl_seconds"].append(key)
        entries = provider.pop("models", [])
        if not isinstance(entries, list):
            raise ConfigError(f'providers.{key}.models: must be a list of models or "*"')
        for index, entry in enumerate(entries):
            if entry == "*":
                provider["discover"] = True
                continue
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                raise ConfigError(f"providers.{key}.models[{index}]: needs a string 'id'")
            entry = dict(entry)
            model_id = f"{key}/{entry.pop('id')}"
            if model_id in models:
                raise ConfigError(f"providers.{key}.models[{index}]: duplicate model {model_id!r}")
            if entry.pop("thinking_budget_default", None) is not None:
                ignored["thinking_budget_default"].append(model_id)
            models[model_id] = entry
        new_providers[key] = provider
    converted["providers"] = new_providers
    if models:
        converted["models"] = models
    return converted, ignored
