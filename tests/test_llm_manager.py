"""Tests de ``AsyncLLMManager``: selección del proveedor y creación del cliente."""

import pytest

from anthropic_client import AnthropicClient
from llm_manager import AsyncLLMManager
from openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def dummy_keys(monkeypatch):
    """Claves ficticias para que los SDK puedan crearse (no hay llamadas de red)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-no-real")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-no-real")


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("openai", OpenAIClient),
        ("OpenAI", OpenAIClient),
        (" ANTHROPIC ", AnthropicClient),
    ],
)
def test_selects_client_from_argument(provider, expected):
    assert isinstance(AsyncLLMManager(provider=provider).get_client(), expected)


def test_reads_provider_from_env_and_argument_has_priority(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
    assert isinstance(AsyncLLMManager().get_client(), AnthropicClient)
    assert isinstance(AsyncLLMManager(provider="openai").get_client(), OpenAIClient)


@pytest.mark.parametrize(
    ("provider", "match"),
    [(None, "No se indicó"), ("   ", "No se indicó"), ("gemini", "no válido")],
)
def test_missing_or_invalid_provider_raises_value_error(provider, match):
    with pytest.raises(ValueError, match=match):
        AsyncLLMManager(provider=provider)


def test_get_client_reuses_instance():
    manager = AsyncLLMManager(provider="openai")
    assert manager.get_client() is manager.get_client()


def test_missing_api_key_propagates_from_get_client(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="Falta la API key"):
        AsyncLLMManager(provider="openai").get_client()
