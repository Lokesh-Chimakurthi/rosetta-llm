"""FastAPI app factory with lifespan management."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, override

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from rosetta import __version__
from rosetta.auth import AuthMiddleware, ensure_safe_bind
from rosetta.auto_mode.classifier import Classifier, describe, prepare
from rosetta.config import Config
from rosetta.errors import (
    RequestRejected,
    http_error_handler,
    rejected_handler,
    unhandled_error_handler,
    validation_error_handler,
)
from rosetta.observability import RequestContextMiddleware, get_logger
from rosetta.routes.chat_completions import router as chat_router
from rosetta.routes.health import router as health_router
from rosetta.routes.messages import router as messages_router
from rosetta.routes.models import refresh_models
from rosetta.routes.models import router as models_router
from rosetta.routes.responses import router as responses_router
from rosetta.upstream import UpstreamClient

_REFRESH_INTERVAL = 300  # seconds

_DESCRIPTION = """\
Rosetta lets any client SDK talk to any provider, whichever of three API formats either side speaks.

**Model ids** are `<provider>/<model>`: the part before the first `/` is a provider key from the config, the rest is the provider's model name (optionally remapped by `upstream_name`). A `claude-code/` prefix is stripped first.

**Inbound formats**, each with its own endpoint and error envelope:

- Anthropic Messages — `POST /v1/messages` ([reference](https://platform.claude.com/docs/en/api/messages)); errors are `{"type": "error", "error": {"type", "message"}}`.
- OpenAI Chat Completions — `POST /v1/chat/completions` ([reference](https://platform.openai.com/docs/api-reference/chat)); errors are `{"error": {"message", "type", "code", "param"}}`.
- OpenAI Responses — `POST /v1/responses` ([reference](https://platform.openai.com/docs/api-reference/responses)); same envelope as Chat Completions.

When the provider speaks the inbound format the body is forwarded verbatim with only `model` rewritten; otherwise it is translated both ways.

**Authentication**: when proxy API keys are configured, send `Authorization: Bearer <key>` or `x-api-key: <key>`. `/health`, `/docs` and `/openapi.json` never need a key.
"""


class _RosettaAPI(FastAPI):
    @override
    def openapi(self) -> dict[str, Any]:
        """FastAPI's schema without its automatic 422: `validation_error_handler` answers 400."""
        if self.openapi_schema is None:
            schema = super().openapi()
            for item in schema.get("paths", {}).values():
                for operation in item.values():
                    operation.get("responses", {}).pop("422", None)
            schemas = schema.get("components", {}).get("schemas", {})
            schemas.pop("HTTPValidationError", None)
            schemas.pop("ValidationError", None)
            self.openapi_schema = schema
        return self.openapi_schema


async def _models_refresh_loop(app: FastAPI, interval: float) -> None:
    while True:
        try:
            await asyncio.sleep(interval)
            await refresh_models(app.state.config, app.state.upstream, app.state.model_snapshot)
        except asyncio.CancelledError:
            break
        except Exception:  # noqa: BLE001 - the loop must outlive any single failed refresh; logged with traceback
            get_logger().exception("models_refresh_loop_error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    config: Config = app.state.config
    classifier: Classifier | None = app.state.classifier
    extra: dict[str, object] = (
        {}
        if classifier is None
        else {"auto_mode": describe(classifier.instructions, classifier.route)}
    )
    get_logger().info(
        "startup",
        version=__version__,
        host=config.host,
        port=config.port,
        log_level=config.log_level,
        providers=[
            {"key": key, "format": prov.format, "discover": prov.discover}
            for key, prov in config.providers.items()
        ],
        **extra,
    )
    await app.state.upstream.start()

    refresh_task = asyncio.create_task(
        refresh_models(app.state.config, app.state.upstream, app.state.model_snapshot)
    )
    loop_task = asyncio.create_task(_models_refresh_loop(app, _REFRESH_INTERVAL))

    try:
        yield
    finally:
        loop_task.cancel()
        refresh_task.cancel()
        for task in (loop_task, refresh_task):
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await app.state.upstream.close()


def create_app(config: Config, *, upstream: UpstreamClient | None = None) -> FastAPI:
    """Build the ASGI app.

    Args:
        upstream: Provider client to use instead of one built from `config`;
            it is started and closed by the app's lifespan.

    Raises:
        InsecureBindError: `config.host` is not loopback, no API keys are
            configured and `proxy.allow_unauthenticated` is false.
        AutoModeSetupError: `auto_mode` is set but its classifier cannot be
            set up; runs the Claude Code CLI when `auto_mode.builtin_rules`
            is `claude_cli`.
    """
    ensure_safe_bind(config)
    app = _RosettaAPI(
        title="Rosetta",
        version=__version__,
        description=_DESCRIPTION,
        redoc_url=None,
        lifespan=lifespan,
        # Every error a client sees uses its API's envelope, never `{"detail": ...}`.
        exception_handlers={
            RequestRejected: rejected_handler,
            StarletteHTTPException: http_error_handler,
            RequestValidationError: validation_error_handler,
            Exception: unhandled_error_handler,
        },
    )
    app.state.config = config
    app.state.upstream = upstream if upstream is not None else UpstreamClient(config)
    app.state.classifier = None
    if config.auto_mode is not None:
        instructions, route = prepare(config, config.auto_mode)
        app.state.classifier = Classifier(
            instructions=instructions,
            route=route,
            upstream=app.state.upstream,
            timeout_s=config.auto_mode.timeout_seconds,
            max_output_tokens=config.auto_mode.max_output_tokens,
        )
    app.state.provider_status = {}
    app.state.model_snapshot = {}
    app.state.model_refresh_lock = asyncio.Lock()

    app.add_middleware(AuthMiddleware, api_keys=config.proxy.resolved_api_keys())
    app.add_middleware(RequestContextMiddleware, config=config)

    app.include_router(health_router)
    app.include_router(messages_router)
    app.include_router(chat_router)
    app.include_router(responses_router)
    app.include_router(models_router)

    return app
