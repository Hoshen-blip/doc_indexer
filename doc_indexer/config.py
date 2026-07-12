"""Configuration loading and validation.

Loads variables from a local ``.env`` file (without overriding real process
environment) and resolves the maximum input file size with the precedence:
CLI argument > ``MAX_FILE_SIZE_MB`` env var > built-in default.

Secret values (``GEMINI_API_KEY``, ``POSTGRES_URL``) are never included in
error messages.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

from dotenv import load_dotenv

from .constants import BYTES_PER_MIB, DEFAULT_MAX_FILE_SIZE_MB
from .errors import ConfigError

_ENV_LOADED = False


def load_env(dotenv_path: str | os.PathLike | None = None) -> None:
    """Load ``.env`` once. Does not override already-set environment variables."""
    global _ENV_LOADED
    if _ENV_LOADED and dotenv_path is None:
        return
    if dotenv_path is None:
        dotenv_path = Path.cwd() / ".env"
    # override=False so real environment variables win over the file.
    load_dotenv(dotenv_path=dotenv_path, override=False)
    _ENV_LOADED = True


def require_secret(name: str) -> str:
    """Return a required secret env var, or raise naming only that variable.

    The error never echoes any configuration value.
    """
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        raise ConfigError(f"Missing required configuration: {name}")
    return value


def get_gemini_api_key() -> str:
    return require_secret("GEMINI_API_KEY")


def get_postgres_url() -> str:
    return require_secret("POSTGRES_URL")


def _coerce_positive_finite_mb(raw: object, source: str) -> float:
    """Parse a size-in-MiB value; raise ConfigError for any invalid form."""
    if raw is None:
        raise ConfigError(f"Invalid maximum file size from {source}: value is missing")
    if isinstance(raw, bool):  # guard: bool is a subclass of int
        raise ConfigError(f"Invalid maximum file size from {source}: {raw!r}")
    if isinstance(raw, str):
        text = raw.strip()
        if text == "":
            raise ConfigError(f"Invalid maximum file size from {source}: value is empty")
        try:
            value = float(text)
        except ValueError:
            raise ConfigError(
                f"Invalid maximum file size from {source}: {raw!r} is not numeric"
            )
    elif isinstance(raw, (int, float)):
        value = float(raw)
    else:
        raise ConfigError(f"Invalid maximum file size from {source}: {raw!r}")

    if math.isnan(value):
        raise ConfigError(f"Invalid maximum file size from {source}: NaN is not allowed")
    if math.isinf(value):
        raise ConfigError(
            f"Invalid maximum file size from {source}: infinite values are not allowed"
        )
    if value <= 0:
        raise ConfigError(
            f"Invalid maximum file size from {source}: must be a positive number, got {value}"
        )
    return value


def resolve_max_file_size_bytes(cli_value: object, env_value: object) -> int:
    """Resolve max size (bytes) with precedence CLI > env > default (50 MiB)."""
    if cli_value is not None:
        mb = _coerce_positive_finite_mb(cli_value, "--max-file-size-mb")
    elif env_value is not None:
        mb = _coerce_positive_finite_mb(env_value, "MAX_FILE_SIZE_MB")
    else:
        mb = float(DEFAULT_MAX_FILE_SIZE_MB)
    return int(mb * BYTES_PER_MIB)


def resolve_max_file_size_bytes_from_env(cli_value: object) -> int:
    """Convenience wrapper reading MAX_FILE_SIZE_MB from the environment."""
    return resolve_max_file_size_bytes(cli_value, os.environ.get("MAX_FILE_SIZE_MB"))
