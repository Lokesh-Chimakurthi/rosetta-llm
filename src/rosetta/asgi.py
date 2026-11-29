"""ASGI entrypoint — creates the app at module level so uvicorn can import it.

uvicorn rosetta.asgi:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

from rosetta.app import create_app
from rosetta.config import load_config, resolve_config_path
from rosetta.observability import setup_logging

# Until the config sets the level: a legacy JSON file warns while loading.
setup_logging("info")
config = load_config(resolve_config_path(None))
setup_logging(config.log_level)
app = create_app(config)
