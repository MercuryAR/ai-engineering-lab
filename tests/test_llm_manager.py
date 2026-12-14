"""Tests de ``AsyncLLMManager``: selección del proveedor y creación del cliente."""

import pytest

from anthropic_client import AnthropicClient
from llm_manager import AsyncLLMManager, UnsupportedProviderError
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
        (" OpenAI ", OpenAIClient),
        (" ANTHROPIC ", AnthropicClient),
    ],
)
def test_selects_client_from_argument(provider, expected):
    assert isinstance(AsyncLLMManager(provider=provider).get_client(), expected)


def test_reads_provider_from_env_and_argument_has_priority(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
    assert isinstance(AsyncLLMManager().get_client(), AnthropicClient)
    assert isinstance(AsyncLLMManager(provider="openai").get_client(), OpenAIClient)


SUPPORTED = "anthropic, openai"


@pytest.mark.parametrize(
    ("provider", "match"),
    [
        (None, "No se indicó"),
        ("", "No se indicó"),
        ("   ", "No se indicó"),
        ("gemini", "no válido"),
        (123, "no válido"),
    ],
)
def test_missing_or_invalid_provider_raises_unsupported_provider_error(provider, match):
    with pytest.raises(UnsupportedProviderError, match=match) as exc_info:
        AsyncLLMManager(provider=provider)
    assert exc_info.value.provider == provider
    assert exc_info.value.supported == ("anthropic", "openai")
    assert SUPPORTED in str(exc_info.value)


def test_empty_env_provider_raises_with_env_hint(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    with pytest.raises(UnsupportedProviderError, match="LLM_PROVIDER"):
        AsyncLLMManager()


def test_unsupported_provider_error_is_value_error_with_value_and_options():
    with pytest.raises(ValueError) as exc_info:
        AsyncLLMManager(provider=" Gemini ")
    assert isinstance(exc_info.value, UnsupportedProviderError)
    message = str(exc_info.value)
    assert "' Gemini '" in message
    assert f"Las opciones válidas son: {SUPPORTED}" in message


def test_long_invalid_provider_is_truncated_in_message():
    with pytest.raises(UnsupportedProviderError) as exc_info:
        AsyncLLMManager(provider="x" * 1000)
    assert len(str(exc_info.value)) < 200


@pytest.mark.parametrize("new_provider", ["gemini", "", None])
def test_get_client_revalidates_provider_changed_after_init(new_provider):
    manager = AsyncLLMManager(provider="openai")
    manager.get_client()
    manager.provider = new_provider
    with pytest.raises(UnsupportedProviderError):
        manager.get_client()


def test_get_client_recreates_client_when_provider_changes_to_other_valid():
    manager = AsyncLLMManager(provider="openai")
    first = manager.get_client()
    assert isinstance(first, OpenAIClient)

    manager.provider = " Anthropic "
    second = manager.get_client()
    assert isinstance(second, AnthropicClient)
    assert manager.get_client() is second


def test_get_client_keeps_client_when_provider_changes_only_in_format():
    manager = AsyncLLMManager(provider="openai")
    first = manager.get_client()
    manager.provider = " OPENAI "
    assert manager.get_client() is first


def test_get_client_reuses_instance():
    manager = AsyncLLMManager(provider="openai")
    assert manager.get_client() is manager.get_client()


def test_missing_api_key_propagates_from_get_client(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="Falta la API key"):
        AsyncLLMManager(provider="openai").get_client()
