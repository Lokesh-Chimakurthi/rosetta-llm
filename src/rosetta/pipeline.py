"""Pipeline dispatcher — passthrough fast path vs translate slow path.

Translation invariants:
  - Inbound request bytes are JSON-decoded once.
  - When inbound format == provider format, we forward verbatim (only the
    `model` field is rewritten on a copied dict; original payload untouched).
  - Otherwise we run inbound parser → IR → provider renderer → upstream call →
    provider parser → IR → inbound renderer.
  - A translated stream runs parse → runaway guard (OpenAI upstreams) →
    ensure_terminal → usage tap → render → auto mode review → keepalive →
    relay; each stage closes the one below it when it ends.
  - Streams open the upstream before the response starts, so an upstream
    error status is the client's status, never an event after HTTP 200.
  - Cancellation: a client disconnect ends the streaming generator (Starlette
    cancels it, or the response closes it); its `finally` and the response's
    background task both close the stream.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from contextlib import AsyncExitStack, aclosing
from datetime import UTC, datetime
from typing import Any, override

import orjson
from fastapi import Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.types import Receive, Scope, Send

from rosetta.auto_mode.classifier import Classifier
from rosetta.auto_mode.review import Review, requested_session, without_review_request
from rosetta.codecs.extras import extras_for
from rosetta.codecs.registry import (
    PARSE_REQUEST,
    PARSE_RESPONSE,
    RENDER_FALLBACKS,
    RENDER_REQUEST,
    RENDER_RESPONSE,
    STREAM_PARSE,
    STREAM_RENDER,
    UPSTREAM_PATH,
)
from rosetta.config import Config, Format, ProviderConfig
from rosetta.errors import (
    REQUEST_UNTRANSLATABLE,
    RESPONSE_UNTRANSLATABLE,
    error_response,
    error_type_for,
    format_stream_error,
    json_response,
    translate_upstream_error,
    transport_error_response,
    transport_status,
    upstream_headers,
)
from rosetta.ir.errors import UntranslatableRequest, UpstreamFailed
from rosetta.ir.events import MessageDeltaEvent
from rosetta.ir.response import Usage
from rosetta.observability import RequestLog, log_translation_failed, request_log
from rosetta.routes.health import record_provider_status
from rosetta.routing import ModelNotFound, Route, resolve_model
from rosetta.stop_reasons import StopInfo
from rosetta.stream_codecs import RenderOptions
from rosetta.stream_codecs.keepalive import keepalive
from rosetta.stream_codecs.runaway import abort_runaway_whitespace
from rosetta.stream_codecs.terminal import ensure_terminal
from rosetta.upstream import (
    UpstreamClient,
    UpstreamError,
    UpstreamResponse,
    UpstreamStatusError,
    UpstreamStream,
)

_STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


async def handle(
    inbound_format: Format,
    payload: dict[str, Any],
    request: Request,
) -> Response:
    config: Config = request.app.state.config
    upstream: UpstreamClient = request.app.state.upstream
    status_dict: dict[str, Any] = request.app.state.provider_status
    rec = request_log()

    model_id = payload.get("model", "")
    rec.model = model_id or None
    try:
        route = resolve_model(model_id, config)
    except ModelNotFound as e:
        rec.error = "model_not_found"
        # OpenAI's own unknown-model reply, and the Open Responses spec's example.
        error_type = None if inbound_format == "anthropic" else "invalid_request_error"
        return error_response(
            inbound_format,
            404,
            str(e),
            error_type=error_type,
            code="model_not_found",
            param="model",
        )
    except ValueError as e:
        rec.error = "invalid_request"
        return error_response(inbound_format, 400, str(e))
    provider, provider_key, upstream_name = route.provider, route.provider_key, route.upstream_name

    # Copy and rewrite the model field without mutating the caller's dict.
    upstream_body = {**payload, "model": upstream_name}
    # Only a JSON true streams; anything else is the upstream's to reject.
    is_stream = payload.get("stream") is True
    upstream_path = UPSTREAM_PATH[provider.format]

    rec.upstream_model = upstream_name
    rec.provider = provider_key
    rec.stream = is_stream
    rec.route = "passthrough" if inbound_format == provider.format else "translate"
    rec.log_started()

    # upstream.py picks what each provider receives (`forward_headers`). Repeated
    # field lines combine into one value, in order (RFC 9110 §5.3).
    client_headers = {
        name: ", ".join(request.headers.getlist(name)) for name in dict.fromkeys(request.headers)
    }

    review: Review | None = None
    if inbound_format == "anthropic" and _rosetta_reviews(provider, inbound_format):
        session = requested_session(payload)
        if session is not None:
            classifier: Classifier | None = request.app.state.classifier
            if classifier is None:
                rec.error = "auto_mode_unreviewed"
                return error_response(inbound_format, 400, _unreviewed_message(model_id))
            review = Review(classifier, session)
            upstream_body, client_headers = without_review_request(upstream_body, client_headers)

    if inbound_format == provider.format:
        return await _passthrough(
            provider_key,
            upstream_path,
            _with_request_params(upstream_body, route),
            is_stream,
            inbound_format,
            request,
            upstream,
            client_headers,
            status_dict,
            review,
        )

    return await _translate(
        inbound_format,
        provider.format,
        upstream_body,
        provider_key,
        upstream_path,
        is_stream,
        request,
        upstream,
        client_headers,
        status_dict,
        review,
        route=route,
    )


def _with_request_params(
    body: dict[str, Any], route: Route, fallbacks: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """`Route.request_body`, recording the dropped keys on the request log."""
    final, dropped = route.request_body(body, fallbacks or {})
    if dropped:
        rec = request_log()
        rec.dropped_params = [*(rec.dropped_params or []), *dropped]
    return final


def _rosetta_reviews(provider: ProviderConfig, inbound_format: Format) -> bool:
    """Whether Rosetta, not the provider, answers Claude Code's auto mode review."""
    return provider.format != inbound_format or provider.auto_mode_review == "rosetta"


def _unreviewed_message(model_id: str) -> str:
    # Claude Code retries without `safeguards` on a 400 that names the field:
    # https://code.claude.com/docs/en/llm-gateway-protocol#feature-pass-through
    return (
        f"safeguards: Rosetta cannot review auto mode tool calls for '{model_id}' because "
        "auto_mode.classifier_model is not set in its config; set it, or start Claude Code "
        "with CLAUDE_CODE_AUTO_MODE_SERVER=0 to use its own classifier"
    )


async def _passthrough(
    provider_key: str,
    upstream_path: str,
    body: dict[str, Any],
    is_stream: bool,
    inbound_format: Format,
    request: Request,
    upstream: UpstreamClient,
    client_headers: dict[str, str],
    status_dict: dict[str, Any],
    review: Review | None,
) -> Response:
    body_bytes = orjson.dumps(body)
    if is_stream:
        try:
            stack, stream = await _open_stream(
                upstream, provider_key, upstream_path, body_bytes, client_headers
            )
        except UpstreamError as e:
            return _transport_failure(inbound_format, provider_key, status_dict, e)
        except UpstreamStatusError as e:
            _record_status_failure(provider_key, status_dict)
            return _relay(e.response)
        try:
            chunks = stream.iter_bytes()
            if review is not None:
                # The stream is rewritten anyway, so it gets keepalives while the classifier works.
                chunks = keepalive(
                    review.stamp_stream(chunks),
                    interval_s=request.app.state.config.proxy.stream_keepalive_seconds,
                    anthropic=True,
                )
            relayed = _relay_stream(
                chunks,
                stack,
                inbound_format,
                provider_key,
                status_dict,
                translated=False,
                summarize=review is not None,
            )
            return _stream_response(relayed, stack, stream.headers)
        except BaseException:
            # No response owns the stream yet, so close it here.
            await stack.aclose()
            raise
    try:
        resp = await upstream.post(provider_key, upstream_path, body_bytes, client_headers)
    except UpstreamError as e:
        return _transport_failure(inbound_format, provider_key, status_dict, e)
    record_provider_status(status_dict, provider_key, ok=resp.ok)
    if not resp.ok:
        request_log().error = "upstream_status"
    elif review is not None:
        try:
            message = resp.json()
        except ValueError:
            message = None
        if isinstance(message, dict):
            return json_response(
                await review.stamp_message(message), resp.status, _client_view(resp.headers)
            )
    return _relay(resp)


def _client_view(headers: Mapping[str, str]) -> dict[str, str]:
    return upstream_headers(headers, now=datetime.now(UTC))


def _relay(resp: UpstreamResponse) -> Response:
    """The upstream response byte for byte, with the upstream headers clients see."""
    return Response(
        content=resp.body,
        status_code=resp.status,
        media_type=resp.headers.get("content-type", "application/json"),
        headers=_client_view(resp.headers),
    )


def _transport_failure(
    fmt: Format, provider_key: str, status_dict: dict[str, Any], err: UpstreamError
) -> Response:
    request_log().error = f"upstream_{err.kind}"
    record_provider_status(status_dict, provider_key, ok=False)
    return transport_error_response(fmt, err)


def _record_status_failure(provider_key: str, status_dict: dict[str, Any]) -> None:
    request_log().error = "upstream_status"
    record_provider_status(status_dict, provider_key, ok=False)


async def _open_stream(
    upstream: UpstreamClient,
    provider_key: str,
    path: str,
    body: bytes,
    client_headers: dict[str, str],
) -> tuple[AsyncExitStack, UpstreamStream]:
    """Open the upstream stream before the client response starts.

    Raises `UpstreamError` / `UpstreamStatusError` as `UpstreamClient.stream`
    does, with nothing left open. Closing the returned stack closes the stream.
    """
    stack = AsyncExitStack()
    stream = await stack.enter_async_context(
        upstream.stream(provider_key, path, body, client_headers)
    )
    return stack, stream


class _EventStreamResponse(StreamingResponse):
    """A StreamingResponse that closes its body generator however the response ends.

    Starlette leaves the body suspended when `send` fails (a client gone under
    ASGI spec 2.4), so its `finally`, which closes the upstream, would wait
    for garbage collection.
    """

    def __init__(self, body: AsyncGenerator[bytes], **kwargs: Any) -> None:
        super().__init__(body, **kwargs)
        self._body = body

    @override
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._body.aclose()


def _stream_response(
    body: AsyncGenerator[bytes], stack: AsyncExitStack, upstream: Mapping[str, str]
) -> StreamingResponse:
    # Idempotent owners of teardown: the body's `finally` (reached by aclose
    # however the response ends) and, for a cancelled body whose cleanup was
    # cut short, this background task.
    return _EventStreamResponse(
        body,
        media_type="text/event-stream",
        headers={**_STREAM_HEADERS, **_client_view(upstream)},
        background=BackgroundTask(stack.aclose),
    )


def _wants_usage(inbound_format: Format, payload: Mapping[str, Any]) -> bool:
    """Whether a Chat client asked for the usage chunk (`stream_options.include_usage`)."""
    if inbound_format != "openai_chat":
        return False
    options = payload.get("stream_options")
    return isinstance(options, dict) and options.get("include_usage") is True


def _record_outcome(rec: RequestLog, usage: Usage | None, stop: StopInfo | None) -> None:
    """Usage and stop reason on the request log; the one writer of `upstream_stop_reason`."""
    if stop is not None:
        rec.stop_reason = stop.reason
        if stop.raw and (stop.unrecognized or rec.debug):
            rec.upstream_stop_reason = stop.raw
    if usage is None:
        return
    rec.input_tokens = usage.input_tokens
    rec.output_tokens = usage.output_tokens
    if rec.debug:
        rec.cache_read_tokens = usage.cache_read_input_tokens
        rec.cache_creation_tokens = usage.cache_creation_input_tokens
        rec.reasoning_tokens = usage.reasoning_tokens


async def _usage_tap(events: AsyncGenerator[Any], rec: RequestLog) -> AsyncGenerator[Any]:
    async with aclosing(events) as source:
        async for event in source:
            if isinstance(event, MessageDeltaEvent):
                _record_outcome(rec, event.usage, event.stop)
            yield event


async def _relay_stream(
    chunks: AsyncGenerator[bytes],
    stack: AsyncExitStack,
    inbound_format: Format,
    provider_key: str,
    status_dict: dict[str, Any],
    *,
    translated: bool,
    summarize: bool,
) -> AsyncGenerator[bytes]:
    """Yield `chunks` until done; failures become an error event.

    `summarize`: log `stream_summary` at the end (a stream Rosetta rewrote).

    A client that leaves ends this generator (Starlette cancels it, or the
    response closes it), and closing it closes the whole chain below it.
    """
    rec = request_log()
    try:
        async with aclosing(chunks) as source:
            async for chunk in source:
                yield chunk
        record_provider_status(status_dict, provider_key, ok=True)
    except UpstreamError as e:
        rec.error = f"upstream_{e.kind}"
        record_provider_status(status_dict, provider_key, ok=False)
        kind = error_type_for(inbound_format, transport_status(e))
        yield format_stream_error(inbound_format, kind, str(e))
    except Exception as e:
        if not translated:
            raise
        log_translation_failed("stream", e)
        kind = error_type_for(inbound_format, 502)
        yield format_stream_error(inbound_format, kind, RESPONSE_UNTRANSLATABLE)
    finally:
        if summarize:
            rec.log_stream_summary()
        await stack.aclose()


async def _translate(
    inbound_format: Format,
    provider_format: Format,
    payload: dict[str, Any],
    provider_key: str,
    upstream_path: str,
    is_stream: bool,
    request: Request,
    upstream: UpstreamClient,
    client_headers: dict[str, str],
    status_dict: dict[str, Any],
    review: Review | None,
    *,
    route: Route,
) -> Response:
    try:
        ir = PARSE_REQUEST[inbound_format](payload)
        dropped = set(ir.raw_extras.keys() - extras_for(ir, provider_format).keys())
        if not route.forwards_cache_control and ir.has_cache_control():
            ir = ir.without_cache_control()
            dropped.add("cache_control")
        upstream_body = _with_request_params(
            RENDER_REQUEST[provider_format](ir), route, RENDER_FALLBACKS[provider_format]
        )
    except UntranslatableRequest as e:
        log_translation_failed("request", e)
        return error_response(inbound_format, 400, str(e))
    except Exception as e:  # noqa: BLE001 - any codec failure on client input becomes a 400; logged
        log_translation_failed("request", e)
        return error_response(inbound_format, 400, REQUEST_UNTRANSLATABLE)
    if dropped:
        request_log().dropped_fields = sorted(dropped)

    if is_stream:
        try:
            stack, stream = await _open_stream(
                upstream, provider_key, upstream_path, orjson.dumps(upstream_body), client_headers
            )
        except UpstreamError as e:
            return _transport_failure(inbound_format, provider_key, status_dict, e)
        except UpstreamStatusError as e:
            _record_status_failure(provider_key, status_dict)
            return translate_upstream_error(
                e.response,
                provider_format,
                inbound_format,
                headers=_client_view(e.response.headers),
            )
        try:
            parsed = STREAM_PARSE[provider_format](stream.iter_bytes())
            if provider_format != "anthropic":
                parsed = abort_runaway_whitespace(parsed)
            ir_events = _usage_tap(
                ensure_terminal(parsed, requested_model=route.requested_id), request_log()
            )
            options = RenderOptions(
                include_usage=_wants_usage(inbound_format, payload),
                requested_model=route.requested_id,
            )
            out_bytes = STREAM_RENDER[inbound_format](ir_events, options)
            if review is not None:
                out_bytes = review.stamp_stream(out_bytes)
            out_bytes = keepalive(
                out_bytes,
                interval_s=request.app.state.config.proxy.stream_keepalive_seconds,
                anthropic=inbound_format == "anthropic",
            )
            relayed = _relay_stream(
                out_bytes,
                stack,
                inbound_format,
                provider_key,
                status_dict,
                translated=True,
                summarize=True,
            )
            return _stream_response(relayed, stack, stream.headers)
        except BaseException:
            await stack.aclose()
            raise

    try:
        resp = await upstream.post(
            provider_key, upstream_path, orjson.dumps(upstream_body), client_headers
        )
    except UpstreamError as e:
        return _transport_failure(inbound_format, provider_key, status_dict, e)

    view = _client_view(resp.headers)
    if not resp.ok:
        _record_status_failure(provider_key, status_dict)
        return translate_upstream_error(resp, provider_format, inbound_format, headers=view)

    record_provider_status(status_dict, provider_key, ok=True)
    try:
        upstream_data = resp.json()
        ir_resp = PARSE_RESPONSE[provider_format](upstream_data)
        out = RENDER_RESPONSE[inbound_format](ir_resp)
    except UpstreamFailed as e:
        request_log().error = "upstream_failed"
        return error_response(inbound_format, e.status, e.message, headers=view)
    except Exception as e:  # noqa: BLE001 - any codec failure on upstream output becomes a 502; logged
        log_translation_failed("response", e)
        return error_response(inbound_format, 502, RESPONSE_UNTRANSLATABLE, headers=view)
    _record_outcome(request_log(), ir_resp.usage, ir_resp.stop)
    if review is not None:
        out = await review.stamp_message(out)
    return json_response(out, headers=view)
