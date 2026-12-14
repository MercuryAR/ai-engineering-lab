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


# --- Reintentos, tiempo de espera y límite de tokens -------------------------


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_defaults_without_env_vars(provider):
    client = AsyncLLMManager(provider=provider).get_client()
    assert client._client.max_retries == 3
    assert client._client.timeout == 60.0
    assert client.max_conversation_tokens is None


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_env_vars_reach_client_and_sdk(monkeypatch, provider):
    monkeypatch.setenv("LLM_MAX_RETRIES", "5")
    monkeypatch.setenv("LLM_TIMEOUT", " 7.5 ")
    monkeypatch.setenv("LLM_MAX_CONVERSATION_TOKENS", "1000")
    client = AsyncLLMManager(provider=provider).get_client()
    assert client._client.max_retries == 5
    assert client._client.timeout == 7.5
    assert client.max_conversation_tokens == 1000


def test_empty_env_vars_use_defaults(monkeypatch):
    for name in ("LLM_MAX_RETRIES", "LLM_TIMEOUT", "LLM_MAX_CONVERSATION_TOKENS"):
        monkeypatch.setenv(name, "  ")
    client = AsyncLLMManager(provider="openai").get_client()
    assert (client._client.max_retries, client._client.timeout) == (3, 60.0)
    assert client.max_conversation_tokens is None


def test_explicit_arguments_override_env_vars(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "5")
    monkeypatch.setenv("LLM_TIMEOUT", "abc")  # Se ignora: hay argumento explícito.
    monkeypatch.setenv("LLM_MAX_CONVERSATION_TOKENS", "1000")
    manager = AsyncLLMManager(
        provider="anthropic", max_retries=0, timeout=30, max_conversation_tokens=50
    )
    client = manager.get_client()
    assert (client._client.max_retries, client._client.timeout) == (0, 30.0)
    assert client.max_conversation_tokens == 50


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_MAX_RETRIES", "abc"),
        ("LLM_MAX_RETRIES", "-1"),
        ("LLM_MAX_RETRIES", "11"),
        ("LLM_MAX_RETRIES", "2.5"),
        ("LLM_TIMEOUT", "abc"),
        ("LLM_TIMEOUT", "0"),
        ("LLM_TIMEOUT", "-3"),
        ("LLM_TIMEOUT", "500"),
        ("LLM_TIMEOUT", "inf"),
        ("LLM_TIMEOUT", "nan"),
        ("LLM_MAX_CONVERSATION_TOKENS", "0"),
        ("LLM_MAX_CONVERSATION_TOKENS", "-10"),
        ("LLM_MAX_CONVERSATION_TOKENS", "1e3"),
        ("LLM_MAX_CONVERSATION_TOKENS", "mil"),
    ],
)
def test_invalid_env_values_raise_with_name_and_value(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as exc_info:
        AsyncLLMManager(provider="openai")
    message = str(exc_info.value)
    assert name in message
    assert repr(value) in message


def test_long_invalid_env_value_is_truncated(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT", "x" * 1000)
    with pytest.raises(ValueError) as exc_info:
        AsyncLLMManager(provider="openai")
    assert len(str(exc_info.value)) < 300


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_retries": 11}, "max_retries"),
        ({"timeout": 0}, "timeout"),
        ({"max_conversation_tokens": 0}, "max_conversation_tokens"),
    ],
)
def test_invalid_explicit_arguments_raise_value_error(kwargs, match):
    with pytest.raises(ValueError, match=match):
        AsyncLLMManager(provider="openai", **kwargs)


def test_invalid_provider_is_reported_before_env_values(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "abc")
    with pytest.raises(UnsupportedProviderError):
        AsyncLLMManager(provider="gemini")
