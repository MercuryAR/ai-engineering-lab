"""Tests de ``chain.py`` sin red: configuración del modelo de chat de LangChain."""

import subprocess
import sys

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from anthropic_client import AnthropicClient
from chain import create_chat_model
from llm_manager import UnsupportedProviderError
from openai_client import OpenAIClient
from schemas import ModelConfig

KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
CLASSES = {
    "openai": (ChatOpenAI, OpenAIClient),
    "anthropic": (ChatAnthropic, AnthropicClient),
}
PROVIDERS = list(KEYS)


@pytest.fixture
def api_keys(monkeypatch, dummy_key):
    """Define claves ficticias para ambos proveedores."""
    for name in KEYS.values():
        monkeypatch.setenv(name, dummy_key)


def _payload(model):
    """Parámetros que LangChain enviaría a la API, sin hacer la llamada."""
    return model._get_request_payload("hola")


def _sdk_client(model):
    """Cliente asíncrono del SDK que usa el modelo de LangChain por dentro."""
    return model._async_client if isinstance(model, ChatAnthropic) else model.root_async_client


@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_comes_from_env_with_module_1_defaults(monkeypatch, api_keys, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    model = create_chat_model()
    chat_class, client_class = CLASSES[provider]
    assert isinstance(model, chat_class)
    assert _payload(model)["model"] == client_class.DEFAULT_MODEL
    sdk_client = _sdk_client(model)
    assert sdk_client.max_retries == client_class.MAX_RETRIES
    assert sdk_client.timeout == client_class.TIMEOUT


@pytest.mark.parametrize("provider", PROVIDERS)
def test_retries_and_timeout_come_from_env(monkeypatch, api_keys, provider):
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_TIMEOUT", "15")
    model = create_chat_model(provider)
    sdk_client = _sdk_client(model)
    assert (sdk_client.max_retries, sdk_client.timeout) == (0, 15)


def test_openai_payload_keeps_zero_temperature(api_keys):
    payload = _payload(create_chat_model("openai"))
    assert payload["temperature"] == 0
    assert payload["reasoning_effort"] == "none"
    assert payload["max_completion_tokens"] == ModelConfig().max_tokens


def test_openai_other_model_does_not_send_reasoning_effort(api_keys):
    config = ModelConfig(model="gpt-4o", temperature=0.2, max_tokens=50)
    payload = _payload(create_chat_model("openai", config))
    assert (payload["model"], payload["temperature"]) == ("gpt-4o", 0.2)
    assert payload["max_completion_tokens"] == 50
    assert "reasoning_effort" not in payload


def test_anthropic_payload_omits_temperature_and_sets_effort(api_keys, recwarn):
    payload = _payload(create_chat_model("anthropic"))
    assert "temperature" not in payload
    assert payload["output_config"] == {"effort": AnthropicClient.EFFORT}
    assert payload["max_tokens"] == ModelConfig().max_tokens
    assert not recwarn.list  # Sin aviso: la temperatura no la eligió quien llama.


def test_anthropic_warns_when_config_sets_temperature(api_keys):
    with pytest.warns(UserWarning, match="Anthropic ignora ModelConfig.temperature=0.2"):
        model = create_chat_model("anthropic", ModelConfig(temperature=0.2))
    assert "temperature" not in _payload(model)


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_api_key_is_a_clear_error(monkeypatch, provider, value):
    if value is not None:
        monkeypatch.setenv(KEYS[provider], value)
    with pytest.raises(ValueError, match=f"define {KEYS[provider]} en el .env"):
        create_chat_model(provider)


def test_invalid_settings_reuse_module_1_errors(monkeypatch, api_keys):
    with pytest.raises(UnsupportedProviderError):
        create_chat_model("gemini")
    monkeypatch.setenv("LLM_TIMEOUT", "abc")
    with pytest.raises(ValueError, match="LLM_TIMEOUT"):
        create_chat_model("openai")


def test_import_does_not_load_env_or_create_clients():
    code = (
        "import dotenv, openai, anthropic\n"
        "def fail(*a, **k): raise SystemExit('efecto al importar')\n"
        "dotenv.load_dotenv = fail\n"
        "openai.AsyncOpenAI.__init__ = fail\n"
        "anthropic.AsyncAnthropic.__init__ = fail\n"
        "import chain\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
