"""Tests de ``OpenAIClient`` y ``AnthropicClient`` contra un proveedor simulado.

Verifican el contrato visible para quien usa el cliente: texto devuelto,
fragmentos del stream, parámetros clave de la solicitud y mensajes de error
controlados. No se hacen llamadas reales.
"""

import asyncio
import warnings

import httpx2
import pytest

from anthropic_client import AnthropicClient
from base_client import BaseLLMClient
from openai_client import OpenAIClient
from schemas import ChatMessage, ModelConfig

PROVIDERS = ["openai", "anthropic"]


async def _collect(fragments):
    return [fragment async for fragment in fragments]


def _call(client, mode, messages):
    """Ejecuta ``generate`` o ``stream`` y devuelve el texto final completo."""
    if mode == "generate":
        return asyncio.run(client.generate(messages))
    return "".join(asyncio.run(_collect(client.stream(messages))))


# --- Respuestas correctas ----------------------------------------------------


@pytest.mark.parametrize("provider", PROVIDERS)
def test_generate_returns_text(fake_provider, messages, provider):
    client, requests = fake_provider(provider, chunks=["Hola", " mundo"])
    assert asyncio.run(client.generate(messages)) == "Hola mundo"
    assert len(requests) == 1


@pytest.mark.parametrize("provider", PROVIDERS)
def test_stream_yields_fragments_in_order(fake_provider, messages, provider):
    chunks = ["La ", "entropía ", "mide ", "el desorden."]
    client, requests = fake_provider(provider, chunks=chunks)
    fragments = asyncio.run(_collect(client.stream(messages)))
    assert fragments == chunks
    assert "".join(fragments) == asyncio.run(client.generate(messages))
    assert requests[0]["stream"] is True


def test_openai_request_parameters(fake_provider, messages):
    client, requests = fake_provider("openai")
    asyncio.run(client.generate(messages, ModelConfig(temperature=0.2, max_tokens=50)))
    body = requests[0]
    assert body["max_completion_tokens"] == 50
    assert "max_tokens" not in body
    assert body["temperature"] == 0.2
    assert body["model"] == client.DEFAULT_MODEL
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_anthropic_request_parameters(fake_provider, messages):
    client, requests = fake_provider("anthropic")
    with pytest.warns(UserWarning, match="Anthropic ignora"):
        asyncio.run(client.generate(messages, ModelConfig(temperature=0.2, max_tokens=50)))
    body = requests[0]
    assert body["system"] == "Responde breve."
    assert body["messages"] == [{"role": "user", "content": "¿Qué es la entropía?"}]
    assert body["max_tokens"] == 50
    assert "temperature" not in body


# --- Anthropic: temperature ignorada con aviso -------------------------------


async def _consume_anthropic(client, mode, messages, config):
    """Llama a ``generate`` o itera ``stream`` desde una corrutina de este archivo."""
    if mode == "generate":
        return await client.generate(messages, config)
    return "".join([fragment async for fragment in client.stream(messages, config)])


@pytest.mark.parametrize("mode", ["generate", "stream"])
def test_anthropic_warns_when_temperature_is_not_default(fake_provider, messages, mode):
    client, requests = fake_provider("anthropic", chunks=["Hola"])
    config = ModelConfig(temperature=0.2)
    expected = r"Anthropic ignora ModelConfig\.temperature=0\.2"
    with pytest.warns(UserWarning, match=expected) as caught:
        result = asyncio.run(_consume_anthropic(client, mode, messages, config))
    assert result == "Hola"  # Es solo un aviso: la solicitud se envía igual.
    assert len(requests) == 1
    assert "temperature" not in requests[0]
    # stacklevel apunta al código de quien llama, no a anthropic_client.py.
    assert caught[0].filename == __file__


@pytest.mark.parametrize("mode", ["generate", "stream"])
@pytest.mark.parametrize("config", [None, ModelConfig(), ModelConfig(temperature=0.7)])
def test_anthropic_no_warning_with_default_temperature(fake_provider, messages, mode, config):
    client, requests = fake_provider("anthropic", chunks=["Hola"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Cualquier aviso haría fallar el test.
        result = asyncio.run(_consume_anthropic(client, mode, messages, config))
    assert result == "Hola"
    assert "temperature" not in requests[0]


def test_anthropic_client_config_temperature_warns(fake_provider, messages):
    client, _ = fake_provider("anthropic")
    client.config = ModelConfig(temperature=1.5)  # Configuración del cliente, no por llamada.
    with pytest.warns(UserWarning, match="Anthropic ignora"):
        asyncio.run(client.generate(messages))


# --- Errores controlados ----------------------------------------------------

OPENAI_ERROR = {"error": {"message": "fallo simulado", "type": "x", "code": "x"}}
OPENAI_QUOTA = {"error": {"message": "sin cuota", "type": "insufficient_quota",
                          "code": "insufficient_quota"}}
ANTHROPIC_ERROR = {"type": "error", "error": {"type": "x", "message": "fallo simulado"}}


@pytest.mark.parametrize("mode", ["generate", "stream"])
@pytest.mark.parametrize(
    ("provider", "status", "error", "expected"),
    [
        ("openai", 401, OPENAI_ERROR, "API key inválida"),
        ("openai", 429, OPENAI_ERROR, "rate limit"),
        ("openai", 429, OPENAI_QUOTA, "cuota agotada"),
        ("openai", 500, OPENAI_ERROR, "no está disponible"),
        ("anthropic", 401, ANTHROPIC_ERROR, "API key inválida"),
        ("anthropic", 429, ANTHROPIC_ERROR, "rate limit"),
        ("anthropic", 500, ANTHROPIC_ERROR, "no está disponible"),
    ],
)
def test_http_errors_return_controlled_message(
    fake_provider, dummy_key, messages, mode, provider, status, error, expected
):
    client, _ = fake_provider(provider, status=status, error=error)
    result = _call(client, mode, messages)
    assert result.startswith(BaseLLMClient.ERROR_PREFIX)
    assert expected in result
    assert dummy_key not in result  # La clave nunca aparece en el mensaje.


@pytest.mark.parametrize("mode", ["generate", "stream"])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_connection_error_returns_controlled_message(fake_provider, messages, mode, provider):
    client, requests = fake_provider(provider, exc=httpx2.ConnectError("sin red"))
    result = _call(client, mode, messages)
    assert result.startswith(BaseLLMClient.ERROR_PREFIX)
    assert "error de red" in result
    assert len(requests) == 1  # El error vino del proveedor simulado, no de la red real.


# --- Errores de programación y configuración --------------------------------


@pytest.mark.parametrize("mode", ["generate", "stream"])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("bad", [[], ["hola"], [{"role": "user", "content": "hola"}]])
def test_invalid_messages_raise_value_error(fake_provider, mode, provider, bad):
    client, requests = fake_provider(provider)
    with pytest.raises(ValueError):
        _call(client, mode, bad)
    assert requests == []  # No se contactó al proveedor.


def test_anthropic_rejects_only_system_messages(fake_provider):
    client, requests = fake_provider("anthropic")
    with pytest.raises(ValueError):
        asyncio.run(client.generate([ChatMessage(role="system", content="solo system")]))
    assert requests == []


@pytest.mark.parametrize("client_class", [OpenAIClient, AnthropicClient])
def test_missing_api_key_raises_value_error(client_class):
    with pytest.raises(ValueError, match="Falta la API key"):
        client_class()
