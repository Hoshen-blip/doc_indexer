"""Tests for configuration loading and file-size resolution/validation."""
import math

import pytest

from doc_indexer import config
from doc_indexer.constants import DEFAULT_MAX_FILE_SIZE_MB
from doc_indexer.errors import ConfigError


# ---- required secret handling -------------------------------------------------

def test_require_secret_returns_value(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "abc123")
    assert config.require_secret("GEMINI_API_KEY") == "abc123"


def test_require_secret_missing_names_only_that_variable(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("POSTGRES_URL", "postgresql://secret:pw@h/db")
    with pytest.raises(ConfigError) as exc:
        config.require_secret("GEMINI_API_KEY")
    msg = str(exc.value)
    assert "GEMINI_API_KEY" in msg
    # Must not leak any other configuration value.
    assert "secret" not in msg
    assert "postgresql://" not in msg


def test_require_secret_empty_is_missing(monkeypatch):
    monkeypatch.setenv("POSTGRES_URL", "   ")
    with pytest.raises(ConfigError) as exc:
        config.require_secret("POSTGRES_URL")
    assert "POSTGRES_URL" in str(exc.value)


# ---- file size precedence -----------------------------------------------------

def test_default_size_when_none_supplied():
    b = config.resolve_max_file_size_bytes(cli_value=None, env_value=None)
    assert b == DEFAULT_MAX_FILE_SIZE_MB * 1024 * 1024
    assert b == 52428800


def test_env_overrides_default():
    b = config.resolve_max_file_size_bytes(cli_value=None, env_value="10")
    assert b == 10 * 1024 * 1024


def test_cli_overrides_env():
    b = config.resolve_max_file_size_bytes(cli_value=5, env_value="10")
    assert b == 5 * 1024 * 1024


@pytest.mark.parametrize("bad", ["0", "-1", "", "   ", "abc", "nan", "inf", "-inf", "NaN", "Infinity"])
def test_invalid_env_size_rejected(bad):
    with pytest.raises(ConfigError):
        config.resolve_max_file_size_bytes(cli_value=None, env_value=bad)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_invalid_cli_size_rejected(bad):
    with pytest.raises(ConfigError):
        config.resolve_max_file_size_bytes(cli_value=bad, env_value=None)


def test_fractional_size_allowed():
    b = config.resolve_max_file_size_bytes(cli_value=1.5, env_value=None)
    assert b == int(1.5 * 1024 * 1024)


def test_resolve_reads_env_var(monkeypatch):
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "7")
    b = config.resolve_max_file_size_bytes_from_env(cli_value=None)
    assert b == 7 * 1024 * 1024


def test_resolve_env_default_when_unset(monkeypatch):
    monkeypatch.delenv("MAX_FILE_SIZE_MB", raising=False)
    b = config.resolve_max_file_size_bytes_from_env(cli_value=None)
    assert b == DEFAULT_MAX_FILE_SIZE_MB * 1024 * 1024
