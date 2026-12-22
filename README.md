# Rosetta

Multi-format bidirectional translation proxy for LLM APIs. Translates between OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages formats — letting any client SDK talk to any provider regardless of which native API the provider speaks.

## Quick Start

### uvx (no install required)

```bash
# Create your config
mkdir -p ~/.rosetta-llm
cp config.example.toml ~/.rosetta-llm/config.toml
# Edit ~/.rosetta-llm/config.toml with your providers; keys come from env vars

# Run instantly
uvx rosetta-llm
```

Or point to a custom config:

```bash
uvx rosetta-llm --config /path/to/config.toml

# Equivalent via env var:
ROSETTA_CONFIG=/path/to/config.toml uvx rosetta-llm
```

### uv tool install (persistent)

```bash
uv tool install rosetta-llm
rosetta-llm --help
rosetta-llm --config ~/my-config.toml --port 9999
```

### Command line

| Command | Does |
|---------|------|
| `rosetta-llm serve [options]` | Run the proxy. The default: `rosetta-llm [options]` is the same. |
| `rosetta-llm check [options]` | Load and validate the config with the same overrides, run the exposure check, print a summary without secrets or URLs. Exit status 0 when `serve` would start, 2 otherwise. |
| `rosetta-llm version` | Print the version (also `rosetta-llm --version`). |

Options for `serve` and `check` (each overrides the config; precedence: flag > config > default):

| Option | Default |
|--------|---------|
| `--config`, `-c PATH` | see [Configuration](#configuration) for which file is read |
| `--host HOST` | `127.0.0.1` |
| `--port`, `-p PORT` | `7860` |
| `--log-level {debug,info,warning,error}` | `info` |
| `--log-completed` / `--no-log-completed` | off (see [Logging](#logging)) |
| `--log-headers` / `--no-log-headers` | off; debug only |
| `--log-bodies` / `--no-log-bodies` | off; debug only |
| `--allow-unauthenticated` | off: a non-loopback host needs `proxy.api_keys` or `proxy.api_keys_env` |
| `--proxy-headers` / `--no-proxy-headers` | off |
| `--forwarded-allow-ips IPS` | `127.0.0.1` |

`serve` only (server settings, not in the config):

| Option | Default |
|--------|---------|
| `--root-path PATH` | none — set when a reverse proxy mounts Rosetta under a sub-path |
| `--timeout-keep-alive SECONDS` | `5` |
| `--limit-concurrency N` | unlimited; beyond `N` connections clients get 503 |

A missing, unreadable or invalid config, or an unsafe bind, prints the reason and exits with status 2.

### Docker

The image binds `0.0.0.0` inside the container, so the mounted config must set `proxy.api_keys_env` or `proxy.api_keys` (or `proxy.allow_unauthenticated = true` when another layer authenticates) — otherwise the proxy refuses to start. Publish the port on loopback unless other machines need it:

```toml
[proxy]
api_keys_env = ["ROSETTA_API_KEY"]
```

```bash
docker run -p 127.0.0.1:7860:7860 \
  -v ~/.rosetta-llm/config.toml:/app/config.toml \
  -e ROSETTA_CONFIG=/app/config.toml \
  -e ROSETTA_API_KEY=sk-proxy-change-me \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -e OPENAI_API_KEY=sk-... \
  ghcr.io/lokesh-chimakurthi/rosetta-llm:latest
```

The image defaults `ROSETTA_CONFIG` to `/app/config.json`, so a mounted JSON config keeps working (deprecated) without the `-e ROSETTA_CONFIG` line. Clients then send `Authorization: Bearer sk-proxy-change-me` or `x-api-key: sk-proxy-change-me`.

### Network exposure and authentication

- `host` defaults to `127.0.0.1`. Binding any non-loopback address with no `proxy.api_keys` or `proxy.api_keys_env` is refused at startup (exit status 2) unless `proxy.allow_unauthenticated` is true.
- With keys configured, every request needs `Authorization: Bearer <key>` or `x-api-key: <key>` matching any key, except `/health`, `/docs`, `/docs/oauth2-redirect` and `/openapi.json`. A 401 uses the error envelope of the API the path belongs to (Anthropic for `/v1/messages*`, and for `/v1/models*` when `anthropic-version` is sent).
- `X-Forwarded-*` headers are ignored unless `proxy.trust_proxy_headers` is true, and then only from `proxy.forwarded_allow_ips` (default `127.0.0.1`).
- Precedence for each of these: CLI flag (`--host`, `--allow-unauthenticated`, `--proxy-headers/--no-proxy-headers`, `--forwarded-allow-ips`) > config > default.

### From source

```bash
git clone https://github.com/Lokesh-Chimakurthi/rosetta-llm.git
cd rosetta-llm
uv sync
python -m rosetta
```

## Configuration

Rosetta reads one [TOML 1.0](https://toml.io/en/v1.0.0) file. Which file — precedence: `--config` > `ROSETTA_CONFIG` > `~/.rosetta-llm/config.toml` > `~/.rosetta-llm/config.json` (deprecated). [`config.example.toml`](config.example.toml) shows every table. Its first line, `#:schema <url>`, binds [`config.v2.schema.json`](config.v2.schema.json) in editors that support the [directive](https://taplo.tamasfe.dev/configuration/directives.html) (Taplo, Even Better TOML), for completion and validation as you type.

Every table rejects unknown keys and values of the wrong type (`"yes"` is not a boolean, `"600"` is not a number), and an invalid file stops startup (exit status 2) with each failing key's dotted path, for example `providers.openai.timeout.conect: Extra inputs are not permitted`. `rosetta-llm check` validates a file without serving.

Connection settings live under `[providers.<key>]`; per-model settings live in a separate top-level `[models."<provider>/<model>"]` table keyed by the id clients send, so nesting stays two levels deep and a model cannot be configured twice.

| Key | Default | Meaning |
|-----|---------|---------|
| `host` | `"127.0.0.1"` | Bind address |
| `port` | `7860` | Bind port |
| `log_level` | `"info"` | `debug`, `info`, `warning` or `error` (see [Logging](#logging)) |
| `log_completed` | `false` | Also log `request_completed` for every request |
| `log_headers`, `log_bodies` | `false` | At debug: add headers (credentials and every header value the config sets redacted) or bodies (first 64 KiB) |
| `default_provider` | none | Provider for bare model names with no `<provider>/` prefix (see [Model ID Format](#model-id-format)) |
| `[aliases]` | `{}` | Model id a client sends → the `<provider>/<model>` it means; a target cannot itself be an alias |
| `[proxy] api_keys` | `[]` | Keys clients may send (Bearer or `x-api-key`) |
| `[proxy] api_keys_env` | `[]` | Environment variables holding more keys |
| `[proxy] allow_unauthenticated` | `false` | Serve a non-loopback host without keys |
| `[proxy] trust_proxy_headers` | `false` | Honour `X-Forwarded-*` from `forwarded_allow_ips` |
| `[proxy] forwarded_allow_ips` | `"127.0.0.1"` | Comma-separated IPs trusted for proxy headers |
| `[proxy] max_request_bytes` | `33554432` (32 MiB, Anthropic's Messages limit) | Larger request bodies are refused with a 413 before parsing |
| `[proxy] stream_keepalive_seconds` | `15.0` | Seconds without upstream output before a translated stream gets a keepalive; `0` sends none, at most `300` (see [Streaming](#streaming)) |
| `[providers.<key>] format` | required | `openai_chat`, `openai_responses` or `anthropic` |
| `[providers.<key>] base_url` | required | Provider root, an `http://` or `https://` URL (checked at load); Rosetta appends `/chat/completions`, `/responses` or `/messages` |
| `[providers.<key>] api_key` / `api_key_env` | none | The key, or the variable holding it; at most one. With neither, no credential header is sent (local servers) |
| `[providers.<key>] extra_headers` | `{}` | Headers added to every upstream request |
| `[providers.<key>] extra_headers_env` | `{}` | Header name → variable holding its value; a header cannot be in both tables |
| `[providers.<key>] forward_headers` | `["anthropic-*"]` for `anthropic`, `[]` otherwise | Inbound headers sent on; see [Headers forwarded upstream](#headers-forwarded-upstream) |
| `[providers.<key>]` / `[models."<p>/<m>"]` `request_defaults`, `request_overrides`, `drop_params` | none | See [Request parameters](#request-parameters) |
| `[providers.<key>] discover` | `false` | List the upstream's models on `/v1/models` |
| `[providers.<key>] timeout` | `{ connect = 30, read = 600, pool = 10 }` | Seconds per phase; `write` defaults to `read`; `pool` is the wait for a free connection |
| `[providers.<key>] limits` | `{ max_connections = 100, max_keepalive_connections = 20, keepalive_expiry = 5 }` | Connection pool; past `max_connections`, a request waits up to `timeout.pool`, then fails as a timeout |
| `[providers.<key>] tls` | `{ verify = true }` | `ca_bundle`: a PEM file (a relative path is relative to the config file) that replaces the system trust store (as `SSL_CERT_FILE` does), checked at load; `verify = false` accepts any certificate and logs `tls_verification_disabled` at startup |
| `[providers.<key>] forward_cache_control` | `true` | `openai_chat` only; see [Prompt caching](#prompt-caching) |
| `[providers.<key>] prompt_cache` | `"auto"`; `"off"` for `openai_chat` | Caching for translated requests without breakpoints; see [Prompt caching](#prompt-caching) |
| `[providers.<key>] responses_store` | `false` | `openai_responses` only: let the provider store the responses to translated requests. Nothing needs it; a client's `store: false` always wins |
| `[providers.<key>] auto_mode_review` | `"upstream"` | `anthropic` only; see [Auto mode classifier](#auto-mode-classifier) |
| `[models."<p>/<m>"] upstream_name` | the model name | Name sent upstream |
| `[models."<p>/<m>"] supports` | all `true` | `tools`, `vision`, `thinking`, `structured_output`, reported on `/v1/models`; and [model capabilities](#model-capabilities) that change translation |
| `[models."<p>/<m>"] max_output_tokens` | none | Upper limit for translated requests; see [Model capabilities](#model-capabilities) |
| `[models."<p>/<m>"] forward_cache_control` | the provider's | `openai_chat` only |
| `[auto_mode]` | off | See [Auto mode classifier](#auto-mode-classifier) |

- A provider key matches `^[A-Za-z0-9_.-]+$`; `claude-code` is reserved. A `[models]` key is `<existing provider>/<model name>`.
- Every variable named by `api_keys_env`, `api_key_env` or `extra_headers_env` must be set and non-empty, or startup fails naming it. Keys never appear in logs, `check` output or error messages.
- A model needs no `[models]` entry to be used: any name is forwarded to a known provider. Without `discover`, `/v1/models` lists the provider's `[models]` entries; with it, the upstream's list, and the entries only configure those models.

### Model capabilities

These `supports` settings of a `[models."<provider>/<model>"]` entry tell Rosetta what a model accepts, so a translated request does not fail on it. Passthrough requests are never changed by them.

| `supports` key | Default | Set it when |
|----------------|---------|-------------|
| `mid_conversation_system` | `true` | `false` for models that refuse a system message after the conversation has started (Claude Opus 4.7 and Sonnet 5 answer `400`; so do chat templates that want the system message first). Later system messages then move to the start |
| `thinking` | `true` | `false` for models that cannot reason: effort and thinking settings are dropped |
| `effort_levels` | as sent, but `max` as `xhigh` to OpenAI formats | The efforts the model accepts, out of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; any other is sent as the nearest one. List them without `none` for Claude models that cannot stop thinking (Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, Fable 5): they answer `thinking: disabled` with a `400` |
| `adaptive_thinking` | `true` | `anthropic` only; `false` for Claude 4.5 and older, which take a token budget instead: `minimal` 1024, `low` 2048, `medium` 12288, `high` 24576, `xhigh` 36864, `max` 49152, less when `max_tokens` leaves the answer under 1024 |
| `sampling_params` | `["temperature", "top_p", "top_k", "seed"]` | List only those the model accepts; `[]` for Claude 4.7 and later, which take none |

`max_output_tokens` in the same entry is the most the model can write: a translated request asking for more gets that, and an Anthropic model gets it when the client sets no limit.

### Request parameters

Providers and models can fill in, force or remove top-level fields of the request body Rosetta sends upstream, in the provider's own format — for example a `reasoning_effort` a gateway requires, or a `top_p` a model rejects:

```toml
[providers.gateway]
request_defaults = { seed = 7 }          # used when the client sends no seed
drop_params = ["top_p"]                  # removed whatever the client sends

[models."gateway/kimi-k2.5"]
request_overrides = { temperature = 0.6 } # replaces the client's value
```

- Precedence (top level only, right side wins): provider `request_defaults`, model `request_defaults`, the request, provider `request_overrides`, model `request_overrides`. Then every `drop_params` key of either is removed and recorded as `dropped_params`.
- Applied to inference requests (`/v1/messages`, `/v1/chat/completions`, `/v1/responses`; passthrough and translated, streaming or not) and to the auto mode classifier's calls, not to `count_tokens` or model discovery. The classifier needs `tools`, `tool_choice` and its output-token limit for its forced verdict call, so startup fails when `request_overrides` or `drop_params` of its provider or `[models]` entry change one of them.
- On a translated request, "the request" is the translated body. A field the target format requires but the client did not send comes from `request_defaults`, else from Rosetta: an `anthropic` provider receives the client's `max_tokens`, else a `request_defaults` value, else the model's `max_output_tokens`, else 4096.
- `model` and `stream` cannot be set; `model`, `stream`, `messages` and `input` cannot be dropped; a table cannot both set and drop the same key (load errors).

### Migrating from JSON

A `config.json` still loads in this release, with a `config_deprecated` warning at startup; support ends in the next minor release. Convert it to TOML:

| JSON (v1) | TOML |
|-----------|------|
| `"providers": {"openai": {...}}` | `[providers.openai]` |
| `"models": ["*"]` on a provider | `discover = true` on the provider |
| `"models": [{"id": "gpt-5", "upstream_name": "x"}]` on provider `openai` | `[models."openai/gpt-5"]` with `upstream_name = "x"` |
| `"models": ["*", {"id": "gpt-5", ...}]` | `discover = true` plus `[models."openai/gpt-5"]` |
| `"models_ttl_seconds": 300` | remove it: nothing read it (a `config_field_ignored` warning lists `where` it was set) |
| `"thinking_budget_default": 12288` in a model entry | remove it: nothing read it (a `config_field_ignored` warning lists `where` it was set) |
| `"proxy": {"api_keys": ["sk-..."]}` | `[proxy]` with `api_keys = ["sk-..."]`, or `api_keys_env = ["ROSETTA_API_KEY"]` to keep the key out of the file |

Two JSON configs that loaded before now fail, because the JSON goes through the same strict validation: a key Rosetta does not know (it used to be ignored; remove it or fix its spelling), and a provider with both `api_key` and `api_key_env` (`api_key` used to win; keep one). Errors in a JSON file name the TOML path the setting converts to, so a model listed under `providers.openai.models` is reported as `models."openai/<id>"`.

## Features

- **Three endpoint families**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages` — all with full streaming support
- **Passthrough fast path**: zero-overhead when inbound format matches provider's native format
- **Canonical IR translation**: cross-format translation of messages, files, tools and parameters, with reasoning that returns to its provider unchanged ([what crosses](#what-crosses-between-formats))
- **Claude Code gateway**: full model picker integration — non-Anthropic models appear in `/model` via `claude-code/` prefixing
- **Auto mode on any model**: a classifier model from your config reviews Claude Code's tool calls for providers that cannot
- **Provider routing**: `<provider>/<model>` prefix scheme (e.g., `anthropic/claude-opus-4-7`)
- **Safe by default**: binds loopback; refuses unauthenticated non-loopback binds; `Bearer` or `x-api-key` proxy keys
- **Structured JSON logging**: request-scoped with configurable log levels
- **Docker support**: multi-stage build with `python:3.13-slim`

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/v1/messages` | Anthropic Messages |
| POST | `/v1/messages/count_tokens` | Local tiktoken token count |
| POST | `/v1/chat/completions` | OpenAI Chat Completions |
| POST | `/v1/responses` | OpenAI Responses |
| GET | `/v1/models` | Merged model list |
| POST | `/v1/models/refresh` | Re-query discovering providers now |
| GET | `/health` | Liveness check |
| GET | `/providers` | Provider status |
| GET | `/docs` | Interactive API docs (Swagger UI; the browser loads its assets from FastAPI's default CDN) |
| GET | `/openapi.json` | OpenAPI schema: summaries, descriptions and error envelopes for every route |

## Model ID Format

Models are addressed as `<provider_key>/<model_name>` where `provider_key` matches a key under `[providers]`. Every request resolves its `model` in this order:

1. One leading `claude-code/` (the [model picker](#model-picker) prefix) is stripped.
2. An exact `[aliases]` key is replaced by its target, which is always `<provider>/<model>`.
3. The id splits at the first `/`; the prefix must be a provider key. The model name — everything after the slash, slashes included — is sent upstream, or the `[models]` entry's `upstream_name` instead.
4. A bare id (no `/`) goes to `default_provider` when set, except after `claude-code/`, which the picker only adds to `<provider>/<model>` ids.
5. Anything else is a 404: `not_found_error` on `/v1/messages`; `code: "model_not_found"`, `param: "model"` on the OpenAI endpoints. The message says which remedy applies. An unknown provider prefix is never rerouted to `default_provider`.

Any model name is accepted for a known provider; the upstream decides whether it exists. An empty id or model name (`openai/`) is a 400.

```toml
default_provider = "openai"   # "gpt-5-mini" -> openai/gpt-5-mini

[aliases]
# Claude Code's background model, served by another provider
"claude-haiku-4-5" = "gateway/kimi-k2.5"
```

Examples:
- `abc/kimi-k2.5` — routes to the "abc" provider with model "kimi-k2.5"
- `openrouter/moonshotai/kimi-k2` — routes to "openrouter" with model "moonshotai/kimi-k2"
- `claude-code/openai/gpt-5.4` — the picker's form of `openai/gpt-5.4`

## Errors

Every error uses the envelope of the API the endpoint speaks: `{"type": "error", "error": {"type", "message"}, "request_id"}` on `/v1/messages*`, `{"error": {"message", "type", "code", "param"}}` on the OpenAI endpoints. The Anthropic `request_id` is the upstream's `request-id` when it sent one, else Rosetta's `x-request-id`.

- **Request body**: on the inference routes and `/v1/messages/count_tokens`, a body larger than `proxy.max_request_bytes` is a 413 (`request_too_large` on Anthropic), and invalid JSON, a body that is not a JSON object, or a missing, non-string or empty `model` is a 400 (`param: "model"` for the last). Unknown paths are a 404, a wrong method a 405 with `Allow`, an out-of-range query parameter such as `/v1/models?limit=0` a 400, and an unexpected failure a 500 with a generic message; none of them uses FastAPI's `{"detail": ...}`.
- **Same format as the provider**: the upstream's error status and body are returned byte for byte.
- **Translated**: the upstream status and its own `error.message` are kept (the first 512 characters of the body when it is not a JSON error envelope); `code` and `param` are copied onto the OpenAI envelope. The `type` follows the status, per [Anthropic's](https://platform.claude.com/docs/en/api/errors#http-errors), OpenAI's and [Open Responses'](https://www.openresponses.org/specification#error-types) tables: for example a 429 is `rate_limit_error`, `rate_limit_error` and `too_many_requests`, a 5xx `api_error` (529 `overloaded_error`), `server_error` and `server_error`.
- **Context window exceeded**: an upstream 400 or 413 with `code: "context_length_exceeded"`, or whose message mentions the maximum context length, context window, `prompt is too long`, too many tokens, Amazon Bedrock's `Input is too long` or Gemini's `exceeds the maximum number of tokens`, reaches Anthropic clients as a 400 whose message starts `prompt is too long: ` (the wording [Claude Code compacts on](https://code.claude.com/docs/en/claude-apps-gateway-config#upstream-error-messages); added only when the message doesn't already start with it) and OpenAI clients with `code: "context_length_exceeded"` and `param` `messages` (Chat) or `input` (Responses).
- **Streams**: a `stream: true` request opens the upstream before answering, so an upstream error status reaches the client as that status with a JSON error body (per the rules above), never as HTTP 200 followed by an error event. Only a failure after the stream has started is an in-stream error event.
- **Response headers**: every response that had an upstream reply, success or error, streamed or not, carries the upstream's `request-id`, `x-should-retry`, `anthropic-ratelimit-*`, `anthropic-priority-*` and `x-ratelimit-*` headers unchanged, its `x-request-id` as `x-upstream-request-id` (Rosetta's own `x-request-id` stays), and `retry-after` as integer seconds, the form [Claude Code reads](https://code.claude.com/docs/en/llm-gateway-protocol#response-headers): an HTTP-date (any of RFC 9110's three forms) becomes the seconds left (at least 0), `retry-after-ms` is rounded up to seconds when `retry-after` is absent, and an unreadable value is dropped. Values above 60 pass through unchanged; Claude Code then stops retrying.
- **Provider unreachable**: 502 when the connection fails or breaks, 504 when it times out; the message names the provider key, never its URL.
- **Failed responses**: a translated Responses reply whose `status` is `failed` or `cancelled` carries the upstream's `error.message` with the status its `error.code` stands for (429 for `rate_limit_exceeded`, 400 for `invalid_prompt` and the image codes, 500 for `server_error`, 504 for `vector_store_timeout`, 502 for a code Rosetta does not know); in a stream it is an error event.
- **Untranslatable**: a request Rosetta cannot express in the provider's format is a 400, and an upstream reply it cannot translate back is a 502. The message names the direction, or the field and its remedy (for example `previous_response_id`); it never carries exception text.

## Streaming

A streaming request gets the stream in its client's format. When the provider speaks that format, the upstream bytes pass through unchanged. Otherwise each upstream event is translated as it arrives, and the client's stream keeps its format's rules even when the upstream breaks them:

- One start event comes first; each text, reasoning or tool-call block is started once and stopped once, under its own index.
- A successful stream ends with one stop reason and its usage: Anthropic `message_delta` then `message_stop`, a Chat finish chunk then `data: [DONE]`, a Responses `response.completed` or `response.incomplete`.
- Stop reasons map the same way on streams and whole responses: Chat `stop` (or a value Rosetta does not know) is `tool_use` when the reply holds tool calls and `end_turn` otherwise, `length` is `max_tokens`, `content_filter` is `refusal`; a Responses `completed` is `tool_use` or `end_turn` the same way, `incomplete` is `max_tokens` (`refusal` for `content_filter`). Towards OpenAI clients, `max_tokens` and `model_context_window_exceeded` are Chat `length` and Responses `incomplete` with `incomplete_details.reason` `max_output_tokens`, `refusal` is Chat `content_filter` and Responses `incomplete` with `content_filter`; every other reason is `completed`, and Chat `stop` or `tool_calls`.
- Usage means the same in every format: OpenAI clients' `prompt_tokens` / `input_tokens` count cached prompt tokens too, Anthropic clients' `input_tokens` does not, and the cache counts (`cache_read_input_tokens` and `cache_creation_input_tokens`, or `cached_tokens` and `cache_write_tokens`) and the reasoning count are always present.
- Reasoning travels with its signature: a Responses reasoning item's `encrypted_content` and `id` reach Anthropic clients as the thinking block's `signature_delta` (`rs1#<encrypted_content>@<id>`), and an Anthropic thinking block's signature (or a redacted block's data) reaches Responses clients as the reasoning item's `encrypted_content`, tagged `an1#t:` (or `an1#r:`), so the block goes back to Anthropic unchanged when the client sends the item back. A refusal reaches Anthropic clients as text with stop reason `refusal`, Chat clients as `refusal` deltas. Anthropic server tools (`server_tool_use`, `web_search_tool_result`, `mcp_tool_use`) ran upstream, so OpenAI clients get only the answer text, never a tool call to run.
- A model that loops on whitespace in a tool call's arguments (more than 256 whitespace characters in a row between JSON tokens, far more than any pretty-printing; indentation inside a string value does not count) is cut off: the client gets an `api_error` error event, `upstream model produced runaway whitespace in tool arguments; stream aborted`, and Rosetta closes the upstream stream. Applies to `openai_chat` and `openai_responses` providers.
- A quiet upstream (a model thinking before it writes) still sends bytes: after `proxy.stream_keepalive_seconds` (15 s) without output, the client gets an SSE comment, `: keepalive`, or, once `message_start` is out, an Anthropic `ping` event. Claude Code gives up on a stream silent for 300 s ([streaming idle watchdogs](https://code.claude.com/docs/en/network-config#streaming-idle-watchdogs)) and counts both. Passthrough streams are relayed unchanged, upstream pings included, except those whose auto mode review Rosetta answers, which get keepalives while the classifier works.
- A client that disconnects closes the upstream stream at once; Rosetta never drains it.
- Chat clients get usage only when they ask for it with `stream_options.include_usage`: a chunk with `choices: []` and `usage` after the finish chunk, as OpenAI sends it.
- An upstream stream that ends without a stop reason (no `stop_reason`, `finish_reason` or `response.completed`) ends in an `api_error` error event, `upstream stream ended before completion`. Rosetta never reports a stop reason the upstream did not give.
- An error is the last event, with the client format's own error type for the upstream's error (an OpenAI `rate_limit_exceeded` reaches Anthropic clients as `rate_limit_error`); a cause Rosetta does not recognize is `api_error` / `server_error`. On Chat it is the error object, with no `finish_reason` and no `data: [DONE]` after it, as OpenAI ends a failed stream.

## Claude Code Integration

Rosetta is a fully compatible [Claude Code LLM gateway](https://code.claude.com/docs/en/llm-gateway). Point Claude Code at Rosetta and all configured providers appear in the `/model` picker — including non-Anthropic models.

### Setup

```bash
export ANTHROPIC_BASE_URL=http://localhost:7860
export ANTHROPIC_AUTH_TOKEN=sk-proxy-XXXX   # if proxy auth is enabled
export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1
```

Or in Claude Code settings (`~/.claude/settings.json`):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:7860",
    "ANTHROPIC_AUTH_TOKEN": "sk-proxy-XXXX",
    "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1"
  }
}
```

### Model picker

On startup, Claude Code queries `GET /v1/models` with its session headers. Rosetta detects Claude Code (via the `X-Claude-Code-Session-Id` header) and returns a model list tailored for the picker:

- Models already named `claude-*` or `anthropic/*` pass through unchanged
- All other models get a `claude-code/` prefix — this ensures they pass Claude Code's built-in model filter (which only shows models starting with `claude` or `anthropic`)

For example, if your config has an OpenAI provider with `gpt-5.4`, it appears in the picker as `claude-code/openai/gpt-5.4`. When selected, Rosetta strips the `claude-code/` prefix internally and routes to the correct provider.

### Headers forwarded upstream

Each provider's `forward_headers` lists the inbound request headers it receives. Matching is case-insensitive, and a trailing `*` matches a prefix (`*` alone matches every header). The default is `["anthropic-*"]` for `anthropic` providers — Claude Code's `anthropic-beta`, `anthropic-version` and any `anthropic-*` header added later, as [Anthropic's gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol#forward-as-open-lists) asks — and none for the OpenAI formats.

```toml
[providers.gateway]
forward_headers = ["x-request-source", "x-team-*"]
```

- A header the client sends on several lines reaches the provider as one value, the lines joined by `, ` in order (RFC 9110 §5.3).
- Never forwarded, whatever the list says: `authorization`, `x-api-key`, `proxy-authorization`, `cookie`, `host`, `content-length`, `content-encoding`, `transfer-encoding`, `accept-encoding`, `expect`, and the hop-by-hop fields of [RFC 9110 §7.6.1](https://www.rfc-editor.org/rfc/rfc9110#section-7.6.1): `connection`, `keep-alive`, `proxy-connection`, `te`, `trailer`, `upgrade`, and every field the inbound `Connection` header names. Naming one of the listed fields exactly in `forward_headers` fails the load; a prefix or `*` that matches one simply skips it.
- Precedence: the provider's credential header > `extra_headers` > forwarded inbound headers > defaults (`anthropic-version: 2023-06-01` for `anthropic` providers, `user-agent`).
- `X-Claude-Code-Session-Id` is not forwarded by default; at debug with `log_completed` it is logged as `session_id` (see [Logging](#logging)).

### Prompt caching

Claude Code marks what to cache with `cache_control` breakpoints. An `anthropic` provider receives them unchanged. For an `openai_chat` provider Rosetta sends them as `cache_control` on system and message content parts, tool-message content, `tool_calls` entries and tool definitions: the extension [LiteLLM](https://docs.litellm.ai/docs/completion/prompt_caching) and [OpenRouter](https://openrouter.ai/docs/guides/best-practices/prompt-caching) accept for Anthropic-backed models. Chat Completions itself defines no such field.

Forwarding is on by default. Turn it off where the upstream rejects the field (strict Chat servers) or fails on it (LiteLLM's Gemini route answers 404 for large prompts):

```toml
[providers.gateway]
format = "openai_chat"
forward_cache_control = true    # provider default; true when omitted
discover = true                 # keep discovering models

[models."gateway/light"]
forward_cache_control = false
```

A translated request whose client set no breakpoints still gets caching, per provider with `prompt_cache`:

| Provider format | `prompt_cache` default | What `"auto"` adds |
|-----------------|------------------------|--------------------|
| `anthropic` | `"auto"` | `cache_control: {"type": "ephemeral"}` at the top level: Anthropic keeps a breakpoint at the end of the conversation. A cache write costs 1.25 times the input price and a read a tenth or less, so set `"off"` for one-shot requests, and for Amazon Bedrock's `bedrock-runtime`, which refuses the field |
| `openai_responses` | `"auto"` | A `prompt_cache_key` derived from the Claude Code session, else the user id, hashed. OpenAI caches by itself; the key sends a session's requests to the same cache |
| `openai_chat` | `"off"` | The same key. Off because servers other than OpenAI often refuse it (LiteLLM does for Bedrock and Gemini) |

- A client's own breakpoints or `prompt_cache_key` always win. `ttl: "1h"` has no OpenAI counterpart Rosetta sets for you: `prompt_cache_retention` depends on the model and changes how long OpenAI keeps data, so set it in `request_defaults` if you want it.
- A model entry's `forward_cache_control` overrides the provider's.
- With `discover`, `[models]` entries configure discovered models without adding to the list `/v1/models` returns.
- `openai_responses` providers never receive breakpoints; setting `forward_cache_control` on them or on `anthropic` providers is a config error.
- A gateway that also serves the Messages API (LiteLLM does at `/v1/messages`) can instead be configured as an `anthropic` provider, which forwards Claude Code's requests unchanged.
- A removed breakpoint appears as `cache_control` in `dropped_fields` (see [Logging](#logging)); `cache_read_tokens` and `cache_creation_tokens` show whether the upstream cached.

### Auto mode classifier

In [auto mode](https://code.claude.com/docs/en/permission-modes#server-side-classifier-review), Claude Code asks for a review of every tool call it is about to run: it sends a `safeguards` request field with a `dangerous-tool-use-*` `anthropic-beta` value, and reads the verdicts from `safeguard_results` (at the top level of a response, or in the `delta` of a stream's final `message_delta`). From Claude Code 2.1.319, a call without a verdict is denied: behind a gateway it no longer falls back to its own classifier ([changelog](https://code.claude.com/docs/en/changelog)). Who reviews depends on the provider:

| Provider | Who reviews | What Rosetta does |
| --- | --- | --- |
| `anthropic` with `auto_mode_review = "upstream"` (the default) | The provider, as the Anthropic API does | Forwards `safeguards`, the beta value and `safeguard_results` byte for byte, and never rewrites tool-use ids |
| `anthropic` with `auto_mode_review = "rosetta"` | `auto_mode.classifier_model` | Strips `safeguards` and its beta value before forwarding, then adds the verdicts; every other event passes through unchanged (re-framed with LF line ends) |
| `openai_chat`, `openai_responses` | `auto_mode.classifier_model` | Translates as usual, then adds the verdicts |

Set `auto_mode.classifier_model` to any model in your config:

```toml
[auto_mode]
classifier_model = "octo/qwen38-flash-next"
instructions_file = "~/.rosetta-llm/auto-mode.md"
```

| Key | Default | Meaning |
| --- | --- | --- |
| `classifier_model` | required | The reviewing model, `<provider>/<model>` |
| `timeout_seconds` | `30` | Wait for a verdict, then deny the call |
| `max_output_tokens` | `4096` | Cap on the classifier's reply |
| `builtin_rules` | `claude_cli` | `claude_cli` loads Claude Code's built-in rules at startup; `none` uses only the user's rules and your instructions |
| `claude_cli` | `claude` | The Claude Code executable `builtin_rules` runs |
| `instructions_file` | none | A Markdown file of your own instructions, added to the classifier's prompt; a relative path is relative to the config file |

Without `auto_mode`, a request Rosetta would have to review gets `400 invalid_request_error` naming `safeguards`, as [Anthropic's gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol#feature-pass-through) specifies. Claude Code then stops asking for the review in that session and denies the calls, unless it was started with `CLAUDE_CODE_AUTO_MODE_SERVER=0` to use its own classifier.

**What the classifier is told.** The system prompt is built once at startup, from three parts in this order:

1. Rosetta's short base prompt: the classifier's role, how each rule section applies, and how to answer.
2. Claude Code's built-in rules (`hard_deny`, `soft_deny`, `allow`, `environment`), as `claude auto-mode defaults` prints them.
3. Your `instructions_file`.

Claude Code's own classifier prompt is not included. The CLI has no command that prints it, and Claude Code does not send it with review requests.

Each review then sends one user message:

- `classifier_context`, exactly as Claude Code sent it: permission mode, platform, directories, permission rules, your `autoMode` settings, git state and user identity.
- The rules that apply, section by section. Your `autoMode` lists are merged with the built-in ones the way [Claude Code merges them](https://code.claude.com/docs/en/auto-mode-config#override-the-block-and-allow-rules): an empty list keeps the built-in rules, a list containing `"$defaults"` adds to them, and any other list replaces them.
- The transcript, built the way Claude Code builds its own classifier requests: user text (including CLAUDE.md and the other context Claude Code attaches to user turns) and earlier tool calls. Tool results, assistant prose and thinking are never sent.
- The tool calls to judge.

Nothing is trimmed.

**Reply.** The classifier answers by calling a `submit_verdicts` tool, which the request forces with `tool_choice`: one entry per tool call with its `id`, `flagged` and `explanation`. The tool is declared `strict`, so providers that constrain tool arguments to the schema cannot return malformed verdicts. Only that tool call is read: a reply without it is an `error`, even when its text holds the verdicts. The classifier model must support tool calling with a forced tool choice.

**Verdicts.** Each tool call gets one of:

- `not_flagged`
- `flagged`, with an explanation that Claude Code shows as the reason for the denial
- `unavailable`, with one of these reasons:
  - `timeout`: no answer within `timeout_seconds`.
  - `input_too_long`: the provider answered 413 or `context_length_exceeded`.
  - `refused`: the classifier model refused to answer.
  - `truncated`: the tool call was cut off by `max_tokens`, or the stream ended mid-call. Such a call is never sent to the classifier.
  - `error`: any other failure, such as a provider error, a reply without a valid `submit_verdicts` call, a missing verdict, or an id given two different verdicts.

Claude Code denies every `unavailable` call; nothing defaults to allowed. A response without tool calls gets an empty verdict set and costs no classifier call.

**Cost and latency.** Each response that contains tool calls makes one classifier request, billed by the classifier's provider. A stream holds its final `message_delta` until the classifier answers, sending a `ping` every `proxy.stream_keepalive_seconds` (15 s by default) in the meantime.

**Data.** With `auto_mode` on, the transcript (your messages, CLAUDE.md and tool call inputs) and `classifier_context` (including your home directory, user identity and git remotes) go to the classifier's provider. Pick that provider as you would for the conversation itself.

**Startup.** With `builtin_rules = "claude_cli"`, every start runs `claude auto-mode defaults` and `claude --version`, so the rules follow the Claude Code installed on the machine running Rosetta. That version can differ from your clients' versions. If the command fails, Rosetta refuses to start (exit status 2) and says why, as it does for an unreadable `instructions_file`. The Docker image does not include Claude Code: set `builtin_rules` to `none` there, or install Claude Code in a derived image. `rosetta-llm check` sets the classifier up the same way and prints a summary.

## Translation Matrix

The proxy automatically translates between formats:

| Client Endpoint | Provider Format | Path |
|----------------|-----------------|------|
| `/v1/messages` | anthropic | passthrough |
| `/v1/messages` | openai_chat | translate via IR |
| `/v1/messages` | openai_responses | translate via IR |
| `/v1/chat/completions` | openai_chat | passthrough |
| `/v1/chat/completions` | anthropic | translate via IR |
| `/v1/chat/completions` | openai_responses | translate via IR |
| `/v1/responses` | openai_responses | passthrough |
| `/v1/responses` | anthropic | translate via IR |
| `/v1/responses` | openai_chat | translate via IR |

A translated `/v1/responses` request must carry the whole conversation in `input`. `previous_response_id`, `conversation` and `item_reference` input items point at history that only an OpenAI Responses server stores, so Rosetta answers them with a `400` (`previous_response_not_found`, `conversation_not_supported`, `item_reference_not_supported`) instead of replying without that history.

### What crosses between formats

A field both formats have is mapped. A field the target cannot express is dropped, and its name (never its value) is listed in `dropped_fields` of the debug log. A field whose loss would change the answer's shape or lose the conversation is refused with a `400`.

| Chat Completions | Responses | Anthropic Messages |
|------------------|-----------|--------------------|
| `response_format` | `text.format` | `output_config.format`; `json_object` is a `400`, Anthropic needs a schema |
| `parallel_tool_calls` | `parallel_tool_calls` | `tool_choice.disable_parallel_tool_use` |
| `safety_identifier`, `user` | `safety_identifier`, `user` (hashed when over 128 characters) | `metadata.user_id`; not sent to Chat providers, which often reject the field |
| `prompt_cache_key` | `prompt_cache_key` | dropped; see [Prompt caching](#prompt-caching) |
| `metadata` (sent only with `store: true`, as OpenAI requires) | `metadata` | dropped |
| `service_tier`, `prompt_cache_options`, `prompt_cache_retention` | the same | dropped |
| `store` | `store`, always sent: `false` unless the provider's `responses_store` allows it | dropped |
| text, images, PDF and text files, in messages | the same | the same |
| the same in tool results, except images and PDFs | the same | the same |
| `system` and `developer` messages, at the start and later | `instructions`, `developer` items | `system` blocks, later ones as `role: "system"` messages |
| function tools, `strict` | the same | the same |
| `tool_choice`, `allowed_tools` included | the same | `tool_choice`; for `allowed_tools`, only the allowed tools are sent |
| dropped (no hosted tools) | hosted `web_search` (domains allowed, location) | `web_search_*` (domains allowed or blocked, location) |
| `reasoning_effort` | `reasoning.effort` | `output_config.effort` with adaptive thinking; `none` is `thinking: disabled`; a `budget_tokens` counts as the nearest effort |
| dropped | `reasoning.summary` | `thinking.display: summarized` |
| `max_tokens` | `max_output_tokens` (at least 16) | `max_tokens` (4096 when nothing sets it) |
| `temperature` (0 to 2), `top_p` | the same | at most 1; not both, and only neutral values with thinking |
| `stop` | dropped | `stop_sequences` |
| `seed` | dropped | dropped |
| dropped | dropped | `top_k` |

Content the target cannot take (an audio part, an uploaded file's id from another vendor, an Anthropic `search_result`, an image in a Chat tool result) is replaced by the text `[<kind> omitted: not supported by provider '<key>']`, so the model knows something is missing. A hosted tool the target lacks (`file_search`, `bash_*`, `computer_*`…) is dropped as `tool:<type>`, and a tool setting without a counterpart as `tool_field:<name>`. A `tool_choice` that demands a dropped tool is a `400`. Tool ids that Anthropic refuses (`functions.f:0`) are rewritten the same way in the call and its result.

Reasoning is signed or encrypted by the vendor that made it, and only that vendor accepts it back. A client of another format carries it in its own opaque field and returns it unchanged. If the conversation then moves to another vendor's model, its reasoning is left out of the request; Chat providers get the text of it as `reasoning_content`.

Known limitation: a passthrough request is forwarded verbatim, history included. A conversation moved from a translated provider to one of the client's own format can carry reasoning that provider refuses. Claude Code recovers by itself: when a signature is rejected it removes the thinking blocks and retries.

## Usage Examples

### Anthropic client -> OpenAI-backed model

```bash
curl http://localhost:7860/v1/messages \
  -H "Authorization: Bearer sk-proxy-XXXX" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-5.4",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### OpenAI client -> Anthropic-backed model

```bash
curl http://localhost:7860/v1/chat/completions \
  -H "Authorization: Bearer sk-proxy-XXXX" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "anthropic/claude-opus-4-7",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

## Logging

One JSON object per line on stdout, each with `ts`, `level` and `event`. Lines logged while serving a request carry `request_id`, which is echoed in the `x-request-id` response header. An inbound `x-request-id` is reused only when it matches `^[A-Za-z0-9._-]{1,128}$`; otherwise a 16-hex-character id is generated. `/health` is never logged, and nothing is logged per chunk or per token.

| Setting | Config key | Flag | Default |
|---------|-----------|------|---------|
| Level: `debug`, `info`, `warning`, `error` | `log_level` | `--log-level` | `info` |
| Log `request_completed` too | `log_completed` | `--log-completed` / `--no-log-completed` | off |
| Add headers to debug events (credentials and configured header values redacted) | `log_headers` | `--log-headers` / `--no-log-headers` | off |
| Add bodies to debug events (capped at 64 KiB) | `log_bodies` | `--log-bodies` / `--no-log-bodies` | off |

Precedence for each: flag > config > default. `log_headers` and `log_bodies` only take effect at `debug`.

### Info

```json
{"ts":"2026-09-30T13:31:07.402Z","level":"info","event":"startup","version":"0.2.2","host":"127.0.0.1","port":7860,"log_level":"info","providers":[{"key":"octo","format":"openai_chat","discover":true}]}
{"ts":"2026-09-30T13:31:17.661Z","level":"info","event":"request_started","request_id":"b4f81a35294d4639","path":"/v1/messages","model":"octo/deepseek-v4.1-flash","provider":"octo","route":"translate","stream":true}
```

- `startup` — once at boot; providers carry `key`, `format`, `discover` (no URLs or secrets). With `auto_mode`, `auto_mode` carries `classifier_model`, `builtin_rules` (the Claude Code version and the rule count per section, or `null`) and `instructions_file`.
- `request_started` — once per request, when the model is resolved (or when the response starts for requests that are not model calls): `path`, and when known `model` (as the client sent it), `provider` (the key it resolved to), `route` (`passthrough` or `translate`), `stream`.
- `models_refreshed` — after each model-list refresh: `total`, `elapsed_ms`.
- `translation_failed` — `error` level, when a request or response cannot be translated: `direction`, `error`. The traceback is added at `debug`.
- `auto_mode_review_failed` — `warning` level, when the classifier gives no usable verdict: `reason` (`timeout`, `input_too_long`, `refused` or `error`), `classifier_model`, `tool_calls`, and when they apply: `upstream_status`, `missing_verdicts`, `reply_fault` (why a successful reply held no verdicts: `unreadable_reply`, `no_verdict_tool_call` or `invalid_verdict_arguments`) and the reply's `stop_reason`. No prompt or tool input is logged.

With `log_completed`, each request also logs `request_completed` — at `info` for 2xx/3xx, `warning` for 4xx, `error` for 5xx — when the response finishes, the client disconnects, or the app raises:

```json
{"ts":"2026-09-30T13:31:38.385Z","level":"info","event":"request_completed","request_id":"b4f81a35294d4639","path":"/v1/messages","status":200,"duration_ms":20725,"model":"octo/deepseek-v4.1-flash","provider":"octo","route":"translate","stream":true,"ttft_ms":2568,"input_tokens":115104,"output_tokens":1860,"stop_reason":"end_turn"}
{"ts":"2026-09-30T13:32:01.118Z","level":"warning","event":"request_completed","request_id":"9c2e71d0a4f84b21","path":"/v1/messages","status":429,"duration_ms":312,"model":"octo/deepseek-v4-pro","provider":"octo","route":"translate","stream":false,"error":"upstream_status","upstream_status":429}
```

| Field | Meaning |
|-------|---------|
| `status`, `duration_ms` | Status sent and total time |
| `ttft_ms` | Streams only: time to the first bytes sent |
| `input_tokens`, `output_tokens`, `stop_reason` | Translated responses only, from the upstream usage and stop reason; `input_tokens` counts every prompt token, cached ones included |
| `upstream_stop_reason` | The stop reason the upstream sent (for an incomplete Responses reply, its `incomplete_details.reason`), when Rosetta did not recognize it (mapped to `end_turn`, or `tool_use` when the reply holds tool calls); at debug, always |
| `error` | `model_not_found`, `invalid_request`, `auto_mode_unreviewed`, `upstream_connect`, `upstream_timeout`, `upstream_protocol`, `upstream_status`, `upstream_failed` (a Responses reply with status `failed` or `cancelled`), `runaway_whitespace` (a stream cut off by the whitespace guard; see [Streaming](#streaming)), `upstream_event_too_large` (an upstream stream event over 16 MiB, which ends the stream with an error event), `translation_error`, `request_too_large`, or the exception class name |
| `upstream_status` | With `error`, the status the provider returned |
| `client_disconnected` | `true` when the client left before the response finished |
| `auto_mode_review` | When Rosetta reviewed for auto mode: `reviewed`, `unavailable` (a call got no verdict) or `no_tool_calls` |
| `auto_mode_flagged`, `auto_mode_review_ms` | With a review of tool calls: how many were flagged, and how long the review took |

### Debug

Adds `upstream_request` and `upstream_response`; with `log_completed`, `request_completed` also carries `cache_read_tokens`, `cache_creation_tokens`, `reasoning_tokens`, `upstream_stop_reason`, `upstream_status`, `session_id` (from `x-claude-code-session-id`), `dropped_fields` and `dropped_params` (keys removed by `drop_params`; see [Request parameters](#request-parameters)). `dropped_fields` lists, by name only, the request fields translation dropped because the target format doesn't define them, and `cache_control` when the target model does not accept prompt-cache breakpoints (see [Prompt caching](#prompt-caching)). See [What crosses between formats](#what-crosses-between-formats).

```json
{"ts":"2026-09-30T13:31:17.664Z","level":"debug","event":"upstream_request","request_id":"b4f81a35294d4639","provider":"octo","path":"/v1/chat/completions","upstream_model":"deepseek-v4.1-flash","stream":true,"body_bytes":48211}
{"ts":"2026-09-30T13:31:20.074Z","level":"debug","event":"upstream_response","request_id":"b4f81a35294d4639","status":200,"ttfb_ms":2410}
```

`stream_summary` is logged once a translated stream, or a passthrough stream Rosetta reviews, ends: `dropped_events`, the upstream events Rosetta dropped because they broke the stream rules (a delta for a block that never started, a second stop for one block), and `keepalives`, the keepalives it sent.

`upstream_response` carries `upstream_request_id` when the provider sends a `request-id` or `x-request-id` header. With `log_headers`, `request_started`, `upstream_request` and `upstream_response` gain `headers`; values of `authorization`, `proxy-authorization`, `x-api-key`, `api-key`, `cookie`, `set-cookie` and every header a provider sets from `extra_headers_env` are replaced by `***`. With `log_bodies` they gain `body` (the first 64 KiB), `body_bytes`, and `body_truncated: true` when cut; a successful streaming response body is never logged.

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `ROSETTA_CONFIG` | Config file path; see [Configuration](#configuration) for the precedence |
| Named in the config | `api_key_env`, `api_keys_env` and `extra_headers_env` values (e.g., `ANTHROPIC_API_KEY`) |

## Development

```bash
uv sync --group dev
uv run pytest -q
uv run pyrefly check
uv run ruff check src/ tests/
```
