"""Tests for the LLM narrator credential helpers."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from max_diff_analyzer.llm_narrator import (
    DEFAULT_BACKEND,
    SUPPORTED_BACKENDS,
    check_credentials,
)


def test_default_backend_is_anthropic() -> None:
    assert DEFAULT_BACKEND == "anthropic/claude-opus-4-7"


def test_supported_backends_set() -> None:
    assert "anthropic/claude-opus-4-7" in SUPPORTED_BACKENDS
    assert "openai/gpt-5.5" in SUPPORTED_BACKENDS
    assert "gemini/gemini-3.1-pro" in SUPPORTED_BACKENDS


@pytest.mark.parametrize(
    "backend,env_var",
    [
        ("anthropic/claude-opus-4-7", "ANTHROPIC_API_KEY"),
        ("openai/gpt-5.5", "OPENAI_API_KEY"),
        ("gemini/gemini-3.1-pro", "GOOGLE_API_KEY"),
    ],
)
def test_check_credentials_missing(backend: str, env_var: str) -> None:
    with patch.dict(os.environ, {}, clear=True):
        warning = check_credentials(backend)
        assert warning is not None
        assert env_var in warning


@pytest.mark.parametrize(
    "backend,env_var",
    [
        ("anthropic/claude-opus-4-7", "ANTHROPIC_API_KEY"),
        ("openai/gpt-5.5", "OPENAI_API_KEY"),
        ("gemini/gemini-3.1-pro", "GOOGLE_API_KEY"),
    ],
)
def test_check_credentials_present(backend: str, env_var: str) -> None:
    with patch.dict(os.environ, {env_var: "sk-fake"}, clear=False):
        assert check_credentials(backend) is None


def test_check_credentials_unknown_backend_no_warning() -> None:
    # Returns None for unknown backends rather than raising.
    assert check_credentials("local/llama") is None
