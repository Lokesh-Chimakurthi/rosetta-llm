"""Config loading: the TOML layout, its validation, secrets, and the legacy JSON layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from rosetta.auto_mode.classifier import prepare
from rosetta.config import (
    SCHEMA_FILE,
    SCHEMA_URL,
    Config,
    ConfigError,
    json_schema,
    load_config,
    resolve_config_path,
)
from tests.support import toml

_ROOT = Path(__file__).resolve().parent.parent
_KEYLESS = {"format": "openai_chat", "base_url": "https://chat.test/v1"}
_CHAT = {**_KEYLESS, "api_key": "sk-literal"}


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def _load(tmp_path: Path, data: dict[str, Any]) -> Config:
    return load_config(_write(tmp_path, "config.toml", toml.dumps(data)))


def _error(tmp_path: Path, data: dict[str, Any]) -> str:
    with pytest.raises(ConfigError) as info:
        _load(tmp_path, data)
    return str(info.value)


_TOML = """\
default_provider = "gw"
log_completed = true

[proxy]
api_keys = ["sk-proxy"]
api_keys_env = ["PROXY_KEY"]

[providers.gw]
format = "openai_chat"
base_url = "https://gw.test/v1"
api_key_env = "GW_KEY"
discover = true
extra_headers_env = { "X-Token" = "GW_TOKEN" }
forward_cache_control = false

[providers.anth]
format = "anthropic"
base_url = "https://anth.test/v1"
api_key = "sk-anth"
auto_mode_review = "rosetta"

[models."gw/light"]
upstream_name = "vendor/light"
supports = { vision = false }
forward_cache_control = true

[models."anth/claude"]

[auto_mode]
classifier_model = "gw/light"
builtin_rules = "none"
"""

_JSON = """\
{
  // v1 layout: models listed per provider
  "default_provider": "gw",
  "log_completed": true,
  "proxy": {"api_keys": ["sk-proxy"], "api_keys_env": ["PROXY_KEY"]},
  "providers": {
    "gw": {
      "format": "openai_chat",
      "base_url": "https://gw.test/v1",
      "api_key_env": "GW_KEY",
      "extra_headers_env": {"X-Token": "GW_TOKEN"},
      "forward_cache_control": false,
      "models": [
        "*",
        {"id": "light", "upstream_name": "vendor/light", "supports": {"vision": false},
         "forward_cache_control": true}
      ],
      "models_ttl_seconds": 60
    },
    "anth": {
      "format": "anthropic",
      "base_url": "https://anth.test/v1",
      "api_key": "sk-anth",
      "auto_mode_review": "rosetta",
      "models": [{"id": "claude", "thinking_budget_default": 2048}]
    }
  },
  "auto_mode": {"classifier_model": "gw/light", "builtin_rules": "none"}
}
"""


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"PROXY_KEY": "sk-env-proxy", "GW_KEY": "sk-gw", "GW_TOKEN": "tok"}.items():
        monkeypatch.setenv(name, value)


@pytest.mark.usefixtures("env")
def test_legacy_json_loads_to_the_same_config_as_its_toml_equivalent(tmp_path: Path) -> None:
    from_toml = load_config(_write(tmp_path, "config.toml", _TOML))
    with capture_logs() as logs:
        from_json = load_config(_write(tmp_path, "config.json", _JSON))

    assert from_json == from_toml
    assert from_toml.providers["gw"].discover is True
    assert from_toml.providers["anth"].discover is False
    assert from_toml.models["gw/light"].upstream_name == "vendor/light"
    assert from_toml.models["gw/light"].supports.vision is False
    assert from_toml.providers["gw"].headers == {"X-Token": "tok"}
    assert from_toml.proxy.resolved_api_keys == {"sk-proxy", "sk-env-proxy"}
    assert [(e["log_level"], e["event"]) for e in logs] == [
        ("warning", "config_deprecated"),
        ("warning", "config_field_ignored"),
        ("warning", "config_field_ignored"),
    ]
    assert logs[0]["remedy"].endswith("#migrating-from-json")
    assert [(e["field"], e["where"]) for e in logs[1:]] == [
        ("models_ttl_seconds", ["gw"]),
        ("thinking_budget_default", ["anth/claude"]),
    ]


def test_toml_loads_without_warnings(tmp_path: Path) -> None:
    with capture_logs() as logs:
        _load(tmp_path, {"providers": {"chat": _CHAT}})
    assert logs == []


@pytest.mark.parametrize(
    ("data", "line"),
    [
        (
            {"providers": {"chat": {**_CHAT, "timeout": {"conect": 5}}}},
            "providers.chat.timeout.conect: Extra inputs are not permitted",
        ),
        (
            {"providers": {"chat": _CHAT}, "models": {"chat/m": {"supports": {"tool": True}}}},
            'models."chat/m".supports.tool: Extra inputs are not permitted',
        ),
        ({"proxy": {"api_key": ["k"]}}, "proxy.api_key: Extra inputs are not permitted"),
        (
            {"providers": {"chat": _CHAT}, "models": {"chat/m": {"supports": {"tools": "yes"}}}},
            'models."chat/m".supports.tools: Input should be a valid boolean',
        ),
        (
            {"providers": {"chat": {**_CHAT, "timeout": {"read": "600"}}}},
            "providers.chat.timeout.read: Input should be a valid number",
        ),
        (
            {"providers": {"chat": {**_CHAT, "api_key": ""}}},
            "providers.chat.api_key: Value should have at least 1 item after validation, not 0",
        ),
        (
            {"providers": {"chat": {**_CHAT, "base_url": "api.openai.com/v1"}}},
            (
                "providers.chat.base_url: must be an http:// or https:// URL with a host, "
                "e.g. https://api.openai.com/v1"
            ),
        ),
        ({"log-level": "info"}, "log-level: Extra inputs are not permitted"),
    ],
)
def test_invalid_key_or_value_is_rejected_by_its_dotted_path(
    tmp_path: Path, data: dict[str, Any], line: str
) -> None:
    assert _error(tmp_path, data).splitlines() == [f"  {line}"]


@pytest.mark.parametrize(
    ("data", "fragment"),
    [
        (
            {"providers": {"chat": _CHAT}, "aliases": {"haiku": "ghost/m"}},
            "aliases.'haiku': no provider 'ghost'",
        ),
        (
            {"providers": {"chat": _CHAT}, "aliases": {"a": "chat/b", "chat/b": "chat/c"}},
            "aliases.'a': target 'chat/b' is itself an alias",
        ),
        (
            {"providers": {"chat": _CHAT}, "models": {"ghost/m": {}}},
            "models.'ghost/m': no provider",
        ),
        ({"providers": {"claude-code": _CHAT}}, "provider key 'claude-code' is reserved"),
        ({"providers": {"a/b": _CHAT}}, 'providers."a/b" (key): String should match pattern'),
        ({"providers": {"chat": _CHAT}, "models": {"chat/": {}}}, 'models."chat/" (key)'),
        (
            {"providers": {"chat": _CHAT}, "default_provider": "ghost"},
            "default_provider 'ghost' is not declared in providers",
        ),
        (
            {"providers": {"chat": {**_CHAT, "api_key_env": "X"}}},
            "providers.chat: set api_key or api_key_env, not both",
        ),
        (
            {
                "providers": {"r": {**_CHAT, "format": "openai_responses"}},
                "models": {"r/m": {"forward_cache_control": False}},
            },
            "models.'r/m': forward_cache_control applies only to 'openai_chat' providers",
        ),
        (
            {"providers": {"p": {**_CHAT, "forward_headers": ["x-team-*", "Cookie"]}}},
            "providers.p: forward_headers: ['Cookie'] are never forwarded",
        ),
        (
            {
                "providers": {
                    "p": {**_CHAT, "request_overrides": {"seed": 1}, "drop_params": ["seed"]}
                }
            },
            "providers.p: drop_params removes 'seed', which request_overrides sets",
        ),
        (
            {
                "providers": {"p": _CHAT},
                "models": {"p/m": {"request_defaults": {"user": "u"}, "drop_params": ["user"]}},
            },
            "models.\"p/m\": drop_params removes 'user', which request_defaults sets",
        ),
        (
            {"providers": {"a": {**_CHAT, "format": "anthropic", "forward_cache_control": True}}},
            "providers.a: forward_cache_control applies only to 'openai_chat' providers",
        ),
        (
            {"providers": {"c": {**_CHAT, "responses_store": True}}},
            "providers.c: responses_store applies only to 'openai_responses' providers",
        ),
    ],
)
def test_invalid_reference_or_combination_fails_the_load(
    tmp_path: Path, data: dict[str, Any], fragment: str
) -> None:
    assert fragment in _error(tmp_path, data)


@pytest.mark.parametrize(
    ("data", "variable"),
    [
        ({"proxy": {"api_keys_env": ["UNSET_PROXY_KEY"]}}, "UNSET_PROXY_KEY"),
        ({"providers": {"p": {**_KEYLESS, "api_key_env": "UNSET_KEY"}}}, "UNSET_KEY"),
        ({"providers": {"p": {**_CHAT, "extra_headers_env": {"X-T": "UNSET_HDR"}}}}, "UNSET_HDR"),
    ],
)
@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_empty_env_var_fails_naming_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, Any],
    variable: str,
    value: str | None,
) -> None:
    if value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, value)
    assert f"environment variable {variable} is not set or is empty" in _error(tmp_path, data)


def test_header_in_both_literal_and_env_tables_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HDR", "from-env")
    provider = {**_CHAT, "extra_headers": {"X-T": "literal"}, "extra_headers_env": {"X-T": "HDR"}}
    assert "header 'X-T' is in both" in _error(tmp_path, {"providers": {"p": provider}})


def test_secrets_never_appear_in_repr_or_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HDR", "secret-from-env")
    monkeypatch.setenv("PROXY_KEY", "secret-proxy-env")
    provider = {
        **_CHAT,
        "api_key": "secret-literal",
        "extra_headers": {"X-Goog-Api-Key": "secret-header"},
        "extra_headers_env": {"X-T": "HDR"},
    }
    proxy = {"api_keys": ["secret-proxy"], "api_keys_env": ["PROXY_KEY"]}
    config = _load(tmp_path, {"proxy": proxy, "providers": {"p": provider}})
    # A failing value must not be echoed; the chained ValidationError reaches
    # tracebacks (the ASGI entrypoint).
    with pytest.raises(ConfigError) as info:
        _load(tmp_path, {"providers": {"p": {**provider, "api_key": ["secret-literal"]}}})
    message = f"{info.value}\n{info.value.__cause__}"

    secrets = ("secret-literal", "secret-header", "secret-from-env", "secret-proxy")
    for secret in (*secrets, "secret-proxy-env"):
        assert secret not in repr(config)
        assert secret not in message
    assert config.providers["p"].credential == "secret-literal"


def test_provider_without_a_key_has_no_credential(tmp_path: Path) -> None:
    assert (
        _load(tmp_path, {"providers": {"local": _KEYLESS}}).providers["local"].credential is None
    )


@pytest.mark.parametrize(
    ("entries", "fragment"),
    [
        ([{"id": "m"}, {"id": "m"}], "providers.p.models[1]: duplicate model 'p/m'"),
        ([{"name": "m"}], "providers.p.models[0]: needs a string 'id'"),
        ("*", 'providers.p.models: must be a list of models or "*"'),
    ],
)
def test_malformed_legacy_model_lists_fail(tmp_path: Path, entries: Any, fragment: str) -> None:
    data = {"providers": {"p": {**_CHAT, "models": entries}}}
    with pytest.raises(ConfigError, match=fragment.replace("[", r"\[").replace("*", r"\*")):
        load_config(_write(tmp_path, "config.json", json.dumps(data)))


@pytest.mark.parametrize(
    ("cli", "env", "home_files", "expected"),
    [
        ("/cli.toml", "/env.toml", ["config.toml", "config.json"], "/cli.toml"),
        (None, "/env.toml", ["config.toml", "config.json"], "/env.toml"),
        (None, None, ["config.toml", "config.json"], "~/config.toml"),
        (None, None, ["config.json"], "~/config.json"),
        (None, None, [], "~/config.toml"),
    ],
)
def test_config_path_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: str | None,
    env: str | None,
    home_files: list[str],
    expected: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    if env is None:
        monkeypatch.delenv("ROSETTA_CONFIG", raising=False)
    else:
        monkeypatch.setenv("ROSETTA_CONFIG", env)
    home = tmp_path / ".rosetta-llm"
    home.mkdir()
    for name in home_files:
        (home / name).write_text("")
    want = Path(expected.replace("~", str(home)))
    assert resolve_config_path(cli) == want


def test_committed_schema_matches_the_config_model() -> None:
    committed = (_ROOT / SCHEMA_FILE).read_text()
    assert committed == json_schema(), (
        f"{SCHEMA_FILE} is stale; regenerate with: uv run python -c "
        "\"from rosetta.config import json_schema; print(json_schema(), end='')\" "
        f"> {SCHEMA_FILE}"
    )


def test_example_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ROSETTA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GATEWAY_API_KEY"):
        monkeypatch.setenv(name, "sk-test")
    monkeypatch.setenv("GATEWAY_TOKEN", "tok")
    example = _ROOT / "config.example.toml"
    assert example.read_text().startswith(f"#:schema {SCHEMA_URL}\n")
    config = load_config(example)
    assert set(config.providers) == {"openai", "anthropic", "gateway", "local"}
    assert config.providers["local"].credential is None


@pytest.mark.parametrize(
    ("tls", "fragment"),
    [
        ({"ca_bundle": "missing.pem"}, "missing.pem is not a file"),
        ({"ca_bundle": "not-pem.txt"}, "not-pem.txt is not a readable PEM bundle"),
        (
            {"verify": False, "ca_bundle": "not-pem.txt"},
            "ca_bundle has no effect with verify = false",
        ),
    ],
)
def test_unusable_ca_bundle_fails_the_load(
    tmp_path: Path, tls: dict[str, Any], fragment: str
) -> None:
    (tmp_path / "not-pem.txt").write_text("not a certificate")
    tls = {**tls, "ca_bundle": str(tmp_path / tls["ca_bundle"])}
    message = _error(tmp_path, {"providers": {"p": {**_CHAT, "tls": tls}}})
    assert fragment in message
    assert message.splitlines()[0].startswith("  providers.p.tls: ")


@pytest.mark.parametrize(
    ("params", "fragment"),
    [
        ({"request_defaults": {"model": "x"}}, "request_defaults cannot set 'model'"),
        ({"request_overrides": {"stream": True}}, "request_overrides cannot set 'stream'"),
        ({"drop_params": ["messages"]}, "drop_params cannot drop 'messages'"),
        ({"drop_params": ["input"]}, "drop_params cannot drop 'input'"),
        ({"drop_params": ["stream"]}, "drop_params cannot drop 'stream'"),
    ],
)
@pytest.mark.parametrize("table", ["provider", "model"])
def test_request_params_that_would_break_routing_fail_the_load(
    tmp_path: Path, params: dict[str, Any], fragment: str, table: str
) -> None:
    data: dict[str, Any] = {"providers": {"p": _CHAT}}
    if table == "provider":
        data["providers"]["p"] = {**_CHAT, **params}
    else:
        data["models"] = {"p/m": params}
    assert fragment in _error(tmp_path, data)


def test_legacy_json_errors_explain_their_toml_paths(tmp_path: Path) -> None:
    data = {"providers": {"p": {**_CHAT, "models": [{"id": "m", "display_name": "M"}]}}}
    with pytest.raises(ConfigError) as info:
        load_config(_write(tmp_path, "config.json", json.dumps(data)))
    first, note = str(info.value).splitlines()
    assert first == '  models."p/m".display_name: Extra inputs are not permitted'
    assert "paths name the TOML layout" in note
    assert note.endswith("#migrating-from-json)")


def test_relative_ca_bundle_is_relative_to_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / "bundle.pem").write_text("not a certificate")
    monkeypatch.chdir(tmp_path)
    data = {"providers": {"p": {**_CHAT, "tls": {"ca_bundle": "bundle.pem"}}}}
    with pytest.raises(ConfigError) as info:
        load_config(_write(config_dir, "config.toml", toml.dumps(data)))
    # Found next to the config (not in the working directory), then rejected as non-PEM.
    assert f"{config_dir / 'bundle.pem'} is not a readable PEM bundle" in str(info.value)


def test_relative_instructions_file_is_relative_to_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / "rules.md").write_text("Never deploy on Fridays.")
    monkeypatch.chdir(tmp_path)
    auto_mode = {"classifier_model": "p/judge", "builtin_rules": "none"}
    data = {"providers": {"p": _CHAT}, "auto_mode": {**auto_mode, "instructions_file": "rules.md"}}
    config = load_config(_write(config_dir, "config.toml", toml.dumps(data)))
    assert config.auto_mode is not None
    instructions, _ = prepare(config, config.auto_mode)
    assert instructions.system_prompt.endswith("Never deploy on Fridays.")
