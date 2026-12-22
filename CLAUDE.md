# rosetta-llm

Multi-format bidirectional LLM proxy. Translates between OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages — letting any client SDK talk to any provider regardless of the provider's native API format.

## Quick commands

```bash
uv sync                        # install deps + dev tools
uv run pytest tests/ -q        # run tests
uv run ruff check src/ tests/  # lint
uv run ruff format src/ tests/ # format
uv run pyrefly check           # type-check (strict preset, src + tests)
uv run python -m rosetta       # start the proxy (reads ~/.rosetta-llm/config.toml)
```

## Running

```bash
# uvx (no install)
uvx rosetta-llm

# uv tool (persistent)
uv tool install rosetta-llm
rosetta-llm serve --config /path/to/config.toml --port 7860   # `serve` is the default command
rosetta-llm check --config /path/to/config.toml               # validate + secret-free summary; exit 2 if serve would refuse
rosetta-llm version

# Docker (config must set proxy.api_keys or api_keys_env: the container binds 0.0.0.0)
docker run -p 127.0.0.1:7860:7860 -v ~/.rosetta-llm/config.toml:/app/config.toml -e ROSETTA_CONFIG=/app/config.toml \
  ghcr.io/lokesh-chimakurthi/rosetta-llm:latest
```

CLI (`__main__.py`, argparse only): `serve` and `check` share `--config/-c`, `--host`, `--port/-p`, `--log-level`, `--allow-unauthenticated`, `--proxy-headers/--no-proxy-headers`, `--forwarded-allow-ips`; `serve` adds `--root-path`, `--timeout-keep-alive`, `--limit-concurrency`. Precedence: CLI flag > config > default. A first argument that is not a command means `serve`. Config and exposure failures print the reason and exit 2.

## Architecture

**Passthrough fast path**: when `inbound_format == provider.format`, forward verbatim — only the `model` field is rewritten (strip prefix / apply `upstream_name`). No IR allocation.

**Translation slow path**: `inbound bytes → IR → provider format → upstream → provider bytes → IR → inbound format`. Streaming uses per-format state machines that emit/consume `CanonicalStreamEvent`.

**Canonical IR** (`ir/`): typed fields only. Translation always crosses formats (same-format requests take the passthrough path and are never parsed), so the IR carries no raw wire data: a field is mapped to a typed IR field, or dropped and named in `dropped_fields`. Never add an untyped carry-over; it leaks one API's fields into another.

## Key design decisions

- **uv project** — always use `uv run <cmd>`, never `.venv/bin/python` directly.
- **No pydantic-ai** — pure httpx2 async. pydantic-ai's agent abstraction obscures wire-level fidelity.
- **Upstream seam** — `upstream.py` is the only module that imports httpx2. Everything else uses `UpstreamClient.post/get/stream`, `UpstreamResponse`, `UpstreamStream`, `UpstreamError` (connect/timeout/protocol, message never names the host) and `UpstreamStatusError` (stream status >= 400, raised on enter). Stream requests send `accept-encoding: identity`; one TLS context per distinct `tls` (`verify`, `ca_bundle`) setting, shared across providers (system trust store via truststore unless `ca_bundle` replaces it); per-provider `timeout` and `limits` map onto the client.
- **No BaseHTTPMiddleware** — blocks SSE streaming. Auth and request-id are pure ASGI middleware.
- **Dockerfile** — multi-stage build using uv. Project is installed into the venv; CMD uses the `rosetta-llm` CLI. `ROSETTA_CONFIG` defaults to `/app/config.json` until JSON support is removed; TOML users set it to their mount.
- **Dockerfile.hf** — Hugging Face Spaces variant. Pulls the GHCR image directly (`FROM ghcr.io/...`) — no clone, no build. Just COPY your config.json in.

## Claude Code gateway

When `ANTHROPIC_BASE_URL` points at Rosetta, Claude Code discovers models via `GET /v1/models` at startup. Rosetta detects Claude Code by the `X-Claude-Code-Session-Id` header and returns a model list tailored for the `/model` picker:

- Models named `claude-*` or `anthropic/*` pass through unchanged.
- All other models get a `claude-code/` prefix — this bypasses Claude Code's built-in filter (which only shows models starting with `claude` or `anthropic`).

On inference, the `claude-code/` prefix is stripped and the model resolves normally. `anthropic` providers receive Claude Code's `anthropic-*` headers (`forward_headers` default); other providers receive none unless configured. `x-claude-code-session-id` is logged as `session_id`, not forwarded.

## Critical invariants

### Anthropic codec
- **Tool-result ordering**: within a user message, all `tool_result` blocks MUST precede any other block; `_user_message` orders them.
- **Tool-use input**: Anthropic's `tool_use.input` is a JSON object. Serialize to `arguments_json_text` (string) in IR via orjson; deserialize back on render.
- **Reasoning** (`codecs/reasoning_carrier.py`, the one home of every wire form): `ReasoningPart.origin` is the API that made it, and only that API accepts it back. `for_client` puts it into a reply, whoever made it; `for_provider` puts it into a request and returns None for another vendor's or unproven reasoning, which is left out (Chat takes the text of any). Carriers: Responses reasoning in an Anthropic `signature` is `rs1#<encrypted_content>@<id>`, compaction `cm1#…`, split on the **last** `@`; the untagged `<encrypted_content>@<id>` issued before still decodes. Anthropic reasoning in a Responses item's `encrypted_content` is `an1#t:<signature>` or `an1#r:<data>`; the item id is only a handle (`rs_` + 24 hex of sha256 on whole responses, the stream's own id on streams). Lossless both ways, streamed or not.
- **Effort and thinking** (`codecs/effort.py`, the one home): `ReasoningConfig.effort` is one scale, `none` to `max`, set at construction. `thinking: disabled` is `none`, a budget the nearest level. Per model, `supports.thinking` (false: nothing is sent), `effort_levels` (clamp to the nearest, ties lower) and `adaptive_thinking` (false: a token budget that leaves the answer 1024 tokens, and none with a forced tool call) decide what goes out. Without `effort_levels`, `max` is `xhigh` for OpenAI formats, and an Anthropic client's `none` is not sent: models that always or never reason refuse it. `reasoning.summary` asks Claude for `display: summarized`; its current models return empty thinking otherwise.
- **cache_control**: parsed into the typed IR field `cache_control` (`CacheControl`, keys kept verbatim) on system blocks, tools and content parts.
- **Usage**: `usage.py` is the one mapping for every format, JSON and SSE alike. IR `Usage.input_tokens` counts every prompt token, cache reads and writes included (OpenAI's meaning). Anthropic's `input_tokens` excludes them, so `from_anthropic` adds them and `to_anthropic` subtracts them (never below 0); `output_tokens_details.thinking_tokens` ↔ `reasoning_tokens`. `from_*` set only the reported fields (streams merge usage per field); `to_*` always write the cache and reasoning counts (Anthropic `cache_read_input_tokens`/`cache_creation_input_tokens`, OpenAI `*_tokens_details`). In a stream, `message_start` usage is merged into the `message_delta` usage, a field the delta reports winning.
- **Tool ids**: `_RequestBlocks` is the one place ids become `[A-Za-z0-9_-]` (requests to Anthropic only; replies keep the upstream's, verdicts are keyed by them). Calls without an id pair with results without one in order.
- **Blank text**: Anthropic refuses empty and whitespace-only text blocks, so requests leave them out, and messages with nothing left.

### Conversation order (`codecs/turns.py`)
- **System text**: what opens the conversation (`instructions`, Anthropic `system`, leading `system`/`developer` messages) is `CanonicalRequest.system`, a list of `SystemBlock`s; later system messages stay `role: "system"` in place, `developer` items for Responses. Anthropic gets blocks, never concatenated, so breakpoints survive; Chat and Responses get one text. `supports.mid_conversation_system = false` moves later ones to the start (`arranged`).
- **Anthropic placement**: a later system message is only valid right after a user turn and before an assistant turn or the end; from anywhere else `_render_messages` holds it until the next user turn ends. After a final assistant turn it becomes a user turn starting with `System: `.
- **Whole turns** (`coalesced`): adjacent assistant messages are joined for Chat and Anthropic, and a system message between a call and its result moves behind the results. Responses items split a turn, and OpenAI refuses a Chat tool call not directly followed by its results.

### Content parts
- `ir.request.MediaSource` (base64, url, file, text) is what images and documents hold; `codecs/content.py` is the one home for `data:` URLs, file names, text documents and placeholders. A `file_id` only crosses between the two OpenAI formats.
- What a format alone defines parses to `OpaquePart(block_type)`. Requests send `[<kind> omitted: not supported by provider '<key>']` in its place; replies leave it out, as streams do. Never `str(block)`.

### OpenAI Chat codec
- **System/developer roles**: both parse to `role: "system"`; see Conversation order.
- **`tool`/`function` role**: each tool message emits one `role=tool` message in the rendered Chat body. Tool results are split from user messages.
- **Stop**: `stop` field accepts string or array. Arrays map to `stop_sequences`; single strings also map.
- **cache_control**: the LiteLLM/OpenRouter extension. Parsed from content parts, `tool_calls` entries and tools. Rendered on system and message content parts, tool-message content, `tool_calls` entries and tools whenever the IR carries a breakpoint; the system prompt is a part list only then, a string otherwise.

### OpenAI Responses codec
- **Input items**: message, function_call, function_call_output, reasoning, compaction; any other type (hosted and custom tool items) is an `OpaquePart`.
- **Output items**: message, function_call, reasoning, compaction.
- **Reasoning**: see the Anthropic codec's reasoning carriers. `summary` accepts concise/detailed/auto; an item with an empty `summary` is read from its `content` (open-weight servers).
- **Phase markers** (commentary/final_answer): dropped. Only Responses has them, and a Responses request to a Responses provider is never parsed.
- **String input**: a string `input` is one user message.
- **Server-side state**: a non-null `previous_response_id` or `conversation`, or an `item_reference` item (its `type` is optional: an item that is only an id), refers to state stored on an OpenAI Responses server. Translating it raises a 400 with the remedy, a code and a param instead of answering without the history; same-format requests pass through unparsed.
- **Statelessness**: requests to Responses providers always carry `store`: true only when `responses_store` allows it and the client did not refuse. `include: ["reasoning.encrypted_content"]` is sent only when the request sets an effort or holds Responses reasoning, since models that do not reason answer it with a 400. With `store: false` OpenAI returns encrypted reasoning unasked.

### Cross-format request fields
- **Structured output** (`codecs/response_format.py`, the one home): `response_format` ↔ `text.format` ↔ `output_config.format`. `json_object` to Anthropic is a 400 naming the provider. OpenAI needs a schema name; one from Anthropic is `response`, and strict when it fits OpenAI's strict mode.
- **User id**: `user_id` ← `safety_identifier`, else its deprecated name `user`, or Anthropic `metadata.user_id`. An Anthropic client's id is not sent to Chat providers: Claude Code always sends one and LiteLLM routes answer an unknown `safety_identifier` with a 400. To Responses it is hashed when over 128 characters.
- **metadata** reaches Chat only with `store: true`; OpenAI refuses it otherwise.
- **Tools** (`codecs/tools.py::selected`, the one rule for what a request carries): function tools always cross; of the hosted ones only web search does, between Anthropic and Responses, under the IR name `web_search`. The rest are dropped as `tool:<type>`, fields without a counterpart as `tool_field:<name>`; a choice that demands a dropped tool is a 400 (`param: tool_choice`). `ToolChoice` is typed; `None` means the client did not say, and nothing is sent. Without tools neither `tool_choice` nor `parallel_tool_calls` is sent. `strict` from Anthropic reaches OpenAI only with a schema its strict mode accepts (`codecs/strict_schema.py`); Anthropic allows optional properties, OpenAI answers them with a 400. Responses always gets `strict` explicitly: it enforces schemas when the field is absent, Chat and Anthropic do not.
- **Limits and sampling** (`codecs/limits.py`, the one home): the client's output limit is capped at the model's `max_output_tokens`; Anthropic, which requires one, gets `RenderTarget.default_max_tokens` (`request_defaults.max_tokens` > `max_output_tokens` > 4096, resolved by `Route.render_target`) when the client sets none; Responses gets at least 16. A sampling parameter the target's API or `supports.sampling_params` lacks is dropped. Claude: temperature at most 1, never with `top_p`, and with thinking only temperature 1 and `top_p` from 0.95.
- **Refusals**: a renderer raises `UntranslatableRequest(message, code=, param=)` when dropping a field would change the answer's shape; the pipeline puts all three in the client's error envelope.

### Pipeline
- **Request parameters**: `Route.request_body` (routing.py) is the one rule for the final inference body (passthrough and translated, after rendering; also the auto mode classifier's calls); `pipeline._with_request_params` records its drops: provider `request_defaults` < model `request_defaults` < request < provider `request_overrides` < model `request_overrides`, top level only; then `drop_params` of both removed and logged as `dropped_params`. Not applied to count_tokens or discovery. `model`/`stream` cannot be set; `model`/`stream`/`messages`/`input` cannot be dropped, and a table cannot set and drop one key (load errors).
- **Header forwarding**: the pipeline hands `UpstreamClient` every inbound header; `upstream._Forwarding` is the one rule for what a provider receives: its `forward_headers` patterns (default `["anthropic-*"]` for `anthropic`, `[]` otherwise; case-insensitive, trailing `*` = prefix), never `config.NEVER_FORWARDED` (naming one exactly is a load error; credentials, cookie, client-computed fields, `expect`, RFC 9110 hop-by-hop fields) nor a field the inbound `Connection` names, never a header the provider sets itself. Precedence: credential > `extra_headers` > forwarded > defaults (`anthropic-version: 2023-06-01`, `user-agent`).
- **Untranslated fields**: a parser lists the top-level fields it has no IR field for in `CanonicalRequest.untranslated` (names only). `RenderTarget.drop` (`codecs/target.py`, built by `Route.render_target`) is the one place a renderer records what it left out; the pipeline logs the names (never values) as `dropped_fields` at debug. `CanonicalRequest.openai` (`OpenAIParams`) holds the fields Chat and Responses define identically; Anthropic targets drop them. Strict upstreams reject unknown fields.
- **Auto mode review**: Claude Code sends `safeguards` (a `dangerous_tool_use` entry with `classifier_context`) plus a `dangerous-tool-use-*` beta, and from 2.1.319 denies any tool call without a verdict in `safeguard_results`; behind a gateway it no longer falls back to its own classifier. `pipeline._rosetta_reviews` is the one rule for who answers. An `anthropic` provider with `auto_mode_review: "upstream"` (the default) gets the request byte for byte, and its `safeguard_results` are relayed verbatim. Every other route gets verdicts from `auto_mode.classifier_model` (`auto_mode/`); `safeguards` and its beta are stripped before forwarding. Without `auto_mode` such a request is a 400 naming `safeguards`, Anthropic's documented gateway refusal. Never rewrite tool-use ids: verdicts are keyed by them. A classifier failure is an `unavailable` verdict, never `not_flagged`. `request_overrides`/`drop_params` of the classifier's provider or model entry may not touch `tools`, `tool_choice` or the output-token limit (`classifier._OWNED_FIELDS`; startup error). The classifier answers only through the forced, strict `submit_verdicts` tool call; free text is never parsed for verdicts (models drop closing braces of hand-written nested JSON). The tool schema is static so it never breaks the prompt-cache prefix. The classifier's prompt is Rosetta's base prompt, then Claude Code's built-in rules (`claude auto-mode defaults`, run at startup), then the operator's `instructions_file`. The rules policy comes from Claude Code; Rosetta owns only the base prompt. The transcript mirrors Claude Code's own classifier: user text and tool calls, never tool results or assistant prose.
- **Prompt-cache breakpoints**: `Route.forwards_cache_control` is the one rule: always for `anthropic`; for `openai_chat` the model entry's `forward_cache_control`, else the provider's (default true; opt out where LiteLLM's Gemini route fails or strict servers reject the field); never for `openai_responses`. Otherwise `_translate` strips them from the IR and logs `cache_control` in `dropped_fields`.
- **Automatic caching** (`prompt_cache`, translated requests only): `auto` gives an Anthropic request without any breakpoint a top-level `cache_control`, and an OpenAI one a `prompt_cache_key` (`codecs/request_fields.py::prompt_cache_key`: the client's, else `rosetta-` + 32 hex of sha256 of the Claude Code session or user id). The default is `auto`, but `off` for `openai_chat`: LiteLLM answers the key with a 400 on Bedrock and Gemini routes. Never for the auto mode classifier, whose prompts all end differently. A `1h` ttl is not mapped: `prompt_cache_retention` depends on the model and changes data retention.
- **Request intake**: `routes.deps.read_payload` (`PayloadDep`) is the one reader of inference and count_tokens bodies: read once, capped at `proxy.max_request_bytes` while streaming in (413), parsed with orjson into a JSON object with a non-empty string `model` (400). Routes never take a pydantic body; `ProxyRequest` only documents it via `openapi_extra`. `errors.py` handlers render routing, query-validation and unhandled errors in the path's envelope. FastAPI's `max_body_size` is not used: Starlette answers its 413 in plain text.
- **Model resolution** (`routing.resolve_model`, the one rule; returns `Route` with `requested_id` and `canonical_id`): strip one `claude-code/`; an exact `[aliases]` key becomes its target; split `<provider_key>/<model_name>` on the first `/`; a bare id goes to `default_provider` unless it came with `claude-code/`. `upstream_name` from `[models]` remaps what we forward. No match raises `ModelNotFound` → 404 (`not_found_error` / `code: model_not_found`, `param: model`); an unknown provider prefix is never rerouted. Empty ids are a 400.
- **Provider status**: recorded after each upstream call; exposed via `GET /providers`.
- **Cancellation**: no per-chunk disconnect polling. A client that leaves ends the relay: under ASGI spec 2.3 (uvicorn) Starlette cancels it, under 2.4 `_EventStreamResponse` closes the body when `send` fails. Every stage wraps its source in `contextlib.aclosing`, so closing the relay closes the chain in order. Teardown has two idempotent owners of the stream's `AsyncExitStack`: `_relay_stream`'s `finally` and the response's background task (Starlette's anyio cancellation re-cancels awaits in a cancelled `finally`).
- **Stream status**: `pipeline._open_stream` enters `UpstreamClient.stream()` before the response starts, so `UpstreamStatusError` becomes a JSON error with the upstream status (byte for byte on passthrough, `translate_upstream_error` otherwise), never HTTP 200 plus an event.
- **Response headers**: `errors.upstream_headers` is the one allowlist of upstream response headers a client receives (`request-id`, `x-should-retry`, `anthropic-ratelimit-*`, `anthropic-priority-*`, `x-ratelimit-*`; `x-request-id` → `x-upstream-request-id`; `retry-after` normalized to integer seconds, clock passed in), applied on every path with an upstream reply.

### Auth and exposure
- `ensure_safe_bind` (auth.py) is the one home of the exposure rule: non-loopback host + no `api_keys` + not `allow_unauthenticated` → `InsecureBindError` from `create_app`; the CLI exits 2.
- Keys are fixed at app creation and compared with `hmac.compare_digest`; Bearer or `x-api-key` may match. Public paths: `/health`, `/docs`, `/docs/oauth2-redirect`, `/openapi.json`.
- `errors.inbound_format_for(path, headers)` is the single home for which error envelope a request gets.
- `errors.py` owns every error body and JSON response in `src/` (`error_body`, `json_response`, `error_response`, `translate_upstream_error`); status → `type` comes from `error_type_for`'s per-format tables, and an upstream's error `type` or `code` → status from `upstream_error_status` (502 when unknown), so a stream `ErrorEvent` carries a status and each renderer builds its event from `error_body` in its own vocabulary. Client-facing codec rejections raise `ir.errors.UntranslatableRequest`, whose message is shown as is; any other codec exception gets a generic message.

### API docs
- FastAPI's default `/docs` (Swagger UI assets from its CDN) and `/openapi.json`; ReDoc is off. Every route declares `summary`, `description` and its error statuses via `routes.schemas.error_responses(fmt, ...)`, which picks the envelope model for the route's format.

### Logging
- `RequestContextMiddleware` owns the per-request `RequestLog` (contextvar, `request_log()`); code sets fields on it instead of logging. `request_started` is emitted once (pipeline after model resolution, else at response start); `request_completed` only with `log_completed`, level by status. `/health` is never logged.
- Debug adds `upstream_request`/`upstream_response` (from `upstream.py`). Headers and bodies appear only with debug plus `log_headers`/`log_bodies`; bodies come from a pass-through receive tap capped at 64 KiB — never buffer the body. No per-chunk counters or logs.
- Credential header values, and every header value a provider's config sets (credential, `extra_headers`, `extra_headers_env`), are redacted; `extra_headers` values are `SecretStr`, so `repr(config)` hides them; startup and error messages never contain provider URLs or keys. README "Logging" documents every event and field.

### Streaming
- **Keepalive**: `stream_codecs/keepalive.keepalive` wraps every translated stream and every passthrough stream Rosetta reviews (other passthrough bytes are untouched): after `proxy.stream_keepalive_seconds` (default 15, 0 disables, at most 300) without a chunk it sends `: keepalive` before the first chunk, then `event: ping` to Anthropic clients and the comment to others, counting `keepalives` in `stream_summary`. A producer task fills a queue bounded at 64 (backpressure), the consumer drains without waiting while items are ready, and the producer is cancelled and awaited on exit. It is the one home of keepalives: the auto mode review adds none of its own, and its wait for verdicts is covered by this stage.
- **SSE**: `sse.py` is the one decoder (`sse_events`, WHATWG event-stream rules, CR/CRLF/LF) every parser reads through, and the one encoder (`OutboundEvent`, `encode_sse`). One event may hold at most `MAX_EVENT_BYTES` (16 MiB, its data lines plus the line being read); past it the decoder raises `EventTooLarge` and the relay ends the stream with an error event, `error: upstream_event_too_large`.
- **Part indices**: parsers give each part the next index of a per-stream counter, never reused; a delta or stop for a part that is not open carries `UNSTARTED_PART`. Chat text and reasoning alternate as separate parts; each tool call is its own.
- **Terminal contract**: `stream_codecs/terminal.ensure_terminal` is the one home of the stream rules on translated streams: one MessageStart first, naming a model (synthesized with the requested model when missing, the requested model filled in when the upstream's names none; renderers use it as is), reused-index starts and deltas/stops for parts not open dropped and counted (`dropped_events`, `stream_summary` at debug; a ping before the start is dropped uncounted, since it breaks no rule), then one merged MessageDelta (first non-null stop, last usage per field) and one MessageStop, or an ErrorEvent last. No stop information → ErrorEvent `api_error` "upstream stream ended before completion"; a stop reason is never fabricated. Renderers trust it and add no terminal of their own; a failed Chat stream ends with the error object (no finish_reason, no `[DONE]`).
- **Renderers**: each codec's `render_events(events, RenderOptions)` yields `OutboundEvent`s and `render` frames them with `encode_sse`. Renderers own outbound indices and ids: Anthropic content-block `index`, Chat `tool_calls[].index` and Responses `output_index` count from 0 in start order; Responses items get fresh `msg_`/`fc_`/`rs_` + uuid4 hex ids, and the response id is the upstream's (`MessageStartEvent.id`) or `resp_` + uuid4 hex. `RenderOptions.include_usage` is the Chat client's `stream_options.include_usage` (`codecs.openai_chat.wants_usage`): the usage chunk (`choices: []`) follows the finish chunk only then.
- **Stop reasons**: `stop_reasons.py` is the one mapping, called by stream and non-stream codecs: `StopReason` (Anthropic's eight values), `from_anthropic/from_chat/from_responses` (Chat `stop` and unknown values and Responses `completed` are `tool_use` when the reply holds tool calls; an Anthropic value as `finish_reason`, as LiteLLM relays Bedrock's, keeps its meaning; Responses `failed`/`cancelled` → None: an error event, or `UpstreamFailed` on a whole response, whose status is the one its `error.code` stands for), `to_anthropic/to_chat/to_responses` (exhaustive `match` with `assert_never`, so a new `StopReason` fails the type check; `refusal` is Responses `incomplete` with `content_filter`, the inverse of `from_responses`). The `from_*` functions are pure and return `StopInfo` (`reason`, `raw`, `stop_sequence`, `unrecognized`); `pipeline._record_outcome` is the one writer of `upstream_stop_reason`: an unrecognized value at any log level, every value at debug, and the stop reason is recorded whether or not the upstream reported usage.
- **Responses stream parse**: one IR part per output item and content kind (a message can hold text and a refusal), opened at its announcement or first delta and stopped only by `response.output_item.done`. `reasoning_summary_text`, `reasoning_text` and `reasoning` deltas are all reasoning; a `.done` event's (or the done item's) full text becomes one delta when no delta carried it; a reasoning item's `encrypted_content` and `id` become a signature delta (the `rs1#` carrier) before its stop. `response.failed` and `error` are an ErrorEvent with the status the upstream `code` stands for; `[DONE]` is ignored.
- **Anthropic stream**: blocks other than text, thinking, redacted_thinking and tool_use (server_tool_use, web_search_tool_result, mcp_tool_use…) emit no part and their deltas are dropped; redacted_thinking is a reasoning part (`PartStartEvent.redacted`) whose signature is its `data`. Rendering, a refusal part is a text block and turns an end_turn stop into `refusal`; signature deltas are held and sent right before their block's `content_block_stop`. Responses rendering puts the signature on the reasoning item of `output_item.done`; Chat renders reasoning as `reasoning_content` and refusals as `refusal` deltas.
- **Runaway guard**: `stream_codecs/runaway.abort_runaway_whitespace`, on Chat and Responses upstreams: more than 256 consecutive JSON whitespace characters outside strings (far above pretty-printing: 4 spaces, 63 levels deep) in one tool call's argument deltas → ErrorEvent `api_error` ("upstream model produced runaway whitespace in tool arguments; stream aborted"), `error: runaway_whitespace`, and the stream ends, so the upstream is closed undrained. Whitespace inside a string (indented code) is content and never counts.
- **Chat stream variants**: reasoning under `reasoning_content` or `reasoning`; tool-call deltas: an unseen `id` starts a new call even at an index another call holds (LiteLLM relays Gemini's parallel calls all at index 0), an id seen before maps back to its call, an `index` without id continues the call it last named, neither continues the last call; usage on the finish chunk, a later chunk or not at all; no `[DONE]`.

### Models endpoint
- Static models: listed in config, emitted immediately.
- `discover = true`: queries upstream `/models` first, falls back to `/v1/models`, on a fixed refresh interval. `[models]` entries of a discovering provider configure discovered models (routing reads them) without adding to the list.
- `display_name` from upstream is preserved when present.
- Anthropic model objects validate against the SDK's `ModelInfo`: `lifecycle` (upstream's, else `active`), `deprecated_at`/`retires_at` and token limits only when upstream states them, the full capabilities shape.
- Per-provider `asyncio.Lock` prevents concurrent fan-out on cache miss.
- **Claude Code**: detected via `x-claude-code-session-id` header. Returns models with `claude-code/` prefix for non-Anthropic models so they appear in the picker.

## Config

TOML (`tomllib`, no dependency); `config.example.toml` is the reference and `config.v2.schema.json` (`config.SCHEMA_FILE`, named by the layout's major version) is generated from `Config` (`tests/test_config.py` fails when it is stale). Path precedence lives in `config.resolve_config_path`: `--config` > `ROSETTA_CONFIG` > `~/.rosetta-llm/config.toml` > `~/.rosetta-llm/config.json` (deprecated).

```toml
host = "127.0.0.1"
port = 7860
log_level = "info"            # log_completed, log_headers, log_bodies: false
default_provider = "<key>"    # optional: bare model names route here

[proxy]
api_keys_env = ["ROSETTA_API_KEY"]   # and/or api_keys = [...]; allow_unauthenticated, trust_proxy_headers, forwarded_allow_ips, max_request_bytes, stream_keepalive_seconds

[providers.<key>]                    # key: ^[A-Za-z0-9_.-]+$, not "claude-code"
format = "openai_chat"               # | openai_responses | anthropic
base_url = "https://..."
api_key_env = "ENV_VAR"              # or api_key; neither = no credential header
extra_headers = {}
extra_headers_env = {}               # header -> env var
discover = false
forward_headers = ["anthropic-*"]   # the anthropic default; [] for other formats
request_defaults = {}                # also request_overrides, drop_params; on [models] entries too
timeout = { connect = 30, read = 600, pool = 10 }   # write defaults to read
limits = { max_connections = 100, max_keepalive_connections = 20, keepalive_expiry = 5 }
tls = { verify = true }              # ca_bundle = "<pem>" replaces the trust store
forward_cache_control = true         # openai_chat only
prompt_cache = "auto"                # auto | off; off is the openai_chat default
responses_store = false              # openai_responses only
auto_mode_review = "upstream"        # anthropic only: upstream | rosetta

[models."<key>/<model>"]             # optional; keyed by the id clients send
upstream_name = "..."
supports = { tools = true, vision = true, thinking = true, structured_output = true, mid_conversation_system = true, adaptive_thinking = true }   # effort_levels = [...]
forward_cache_control = false        # openai_chat only

[aliases]
"<id a client sends>" = "<key>/<model>"   # target is never itself an alias

[auto_mode]
classifier_model = "<key>/<model>"   # timeout_seconds, max_output_tokens, builtin_rules, claude_cli, instructions_file
```

- Every table is `extra="forbid"`, `strict` (no type coercion; `ca_bundle` alone accepts a string path) and `hide_input_in_errors`; `load_config` raises `ConfigError` naming each failing key by dotted path.
- Secrets resolve at load (`ProviderConfig.credential`, `.headers`, `ProxyConfig.resolved_api_keys`); they live in private attributes, so `repr(config)` never shows them. Every named env var must be set and non-empty.
- Legacy JSON (`.json`/`.jsonc`) is converted by `_convert_legacy` into the same `Config`, warning `config_deprecated` (and `config_field_ignored` for `models_ttl_seconds` and `thinking_budget_default`, which nothing read). Removed in the next minor release.

Model id format: `<provider_key>/<model_name>` (e.g., `anthropic/claude-opus-4-7`).

## Tests

- `tests/codecs/test_roundtrip.py` — codec property tests: Anthropic round-trip, tool-use input as object, tool-result ordering, Chat→Anthropic tool-call ID preservation, Anthropic thinking and redacted_thinking through a Responses client turn, streamed and not, response round-trip, streaming partial-JSON buffering, Chat `cache_control` reaching Anthropic.
- `tests/codecs/test_content.py` — each content part and tool result in another format, placeholders, blank text, tool ids, tool input as an object.
- `tests/codecs/test_tools.py` — function tools, web search, dropped hosted tools and every tool choice form in another format.
- `tests/codecs/test_turns.py` — system text at the start and later, Anthropic's placement rule, whole assistant turns.
- `tests/codecs/test_reasoning.py` — reasoning returns to its vendor unchanged (streamed and not, old carriers included) and reaches no other.
- `tests/codecs/test_effort.py` — effort, budgets, thinking types and summaries by what the model supports.
- `tests/codecs/test_limits.py` — output limits and sampling per target and model.
- `tests/codecs/test_responses_state.py` — `store`, `include` and refused references to stored state.
- `tests/codecs/test_translation.py` — what a request becomes in another format, as tables: every field mapped, or dropped and named in `dropped_fields`. `tests/support/render.py` holds `target()` and `translate(source, to, body)`.
- `tests/stream_codecs/test_matrix.py` — every upstream fixture translated for every other client format through the app: the client format's validator, then text, reasoning, refusal, tool calls, stop and usage against hand-derived expectations. Failing pairs are strict xfails naming the task that fixes them (`0006` for every Responses client).
- `tests/stream_codecs/test_terminal.py` — each `ensure_terminal` rule; `tests/stream_codecs/test_parse.py` — parser properties on every fixture (unique part indices); `tests/test_sse.py` — the decoder against the WHATWG examples, any chunking, and the validators' `parse_sse`; `tests/stream_codecs/test_runaway.py` — the whitespace guard's boundary and string rules, and an undrained, closed upstream end to end; `tests/stream_codecs/test_keepalive.py` — on a source the test releases chunk by chunk, so no rule depends on timing: comments before the first event, pings after it for Anthropic clients, the exact count, 0 disabling, the queue bound and closing; app tests only prove the stage is wired in; `tests/stream_codecs/test_teardown.py` — a client gone mid-stream (ASGI 2.3 and 2.4, passthrough and translated) closes the upstream undrained.
- `tests/support/upstream.py` — `FakeUpstream` (an httpx2 transport routing by provider key and path, recording every request; `add_json`, `add_sse` with fixture name or bytes plus `chunk_size`/`delay_s`, `add_error`, `streams_opened`/`streams_closed`, `chunks_served`), `build_client(config, fake)` and `load_fixture(fmt, name)`. Tests never patch the network.
- `tests/support/contracts.py` — SDK-schema plus lifecycle validators for every wire format (`validate_anthropic_message/stream`, `validate_chat_completion/stream`, `validate_chat_error_stream`, `validate_response/responses_stream`); each failure starts with `[<rule>]`.
- `tests/fixtures/sse/<format>/` — upstream SSE fixtures (text, tool_call, reasoning, error_midstream and the variants the matrix lists), each opening with a comment naming the documentation it follows.
- `tests/test_harness.py` — the harness itself: fixtures pass, targeted mutations fail their named rule, passthrough stays byte-identical under any upstream chunking (hypothesis).
- `tests/test_upstream.py` — `UpstreamClient` contract: error-status streams, capped error body, stream headers, credential header only with a key, configured timeouts on each request, `max_connections` and `pool` against a loopback server, transport-error kinds without host leakage.
- `tests/test_routing.py` — the resolution order table (gateway prefix, aliases, default provider, slashes in model names) and unknown prefixes never rerouted.
- `tests/test_config.py` — TOML and its legacy-JSON equivalent load equal, unknown keys by dotted path, reference and env-var failures, secrets absent from `repr` and errors, path precedence, schema freshness, the example loads. `tests/support/toml.py` writes TOML for test configs.
- `tests/test_e2e.py` — FastAPI TestClient + FakeUpstream: health, models, count_tokens, Chat passthrough, Anthropic→Chat translation, unknown model 404 in each inbound envelope, upstream-error format matching, auth, stream passthrough, auto mode passthrough (keeps `safeguards`/`safeguard_results`), prompt-cache breakpoints sent to Chat models unless opted out at provider or model level, `[models]` entries of a discovering provider, header forwarding per provider (`forward_headers`, never-forwarded names, precedence), request parameter merge order and drops (passthrough, translated, streaming), Anthropic `max_tokens` from client, default or fallback.
- `tests/test_prompt_cache.py` — automatic caching per provider format, its defaults, and the client's own settings winning.
- `tests/test_auto_mode.py` — Rosetta's auto mode review end to end: verdicts on translated and `auto_mode_review: "rosetta"` responses (JSON and SSE), what the classifier is sent (no tool results or assistant prose), every failure as `unavailable`, truncated tool calls, the unconfigured 400, built-in rules from a fake `claude` executable, setup errors, logging.

Run with: `uv run pytest tests/ -q`.
