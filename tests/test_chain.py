"""Tests de ``chain.py`` sin red: modelo de chat, prompt y cadena de extracción."""

import asyncio
import json
import subprocess
import sys

import anthropic
import openai
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from anthropic_client import AnthropicClient
from chain import (
    EXTRACTION_PROMPT,
    FORMAT_INSTRUCTIONS,
    MAX_ATTEMPTS,
    IncompleteResponseError,
    InvalidFormatError,
    RefusedResponseError,
    build_chain,
    create_chat_model,
)
from llm_manager import UnsupportedProviderError
from openai_client import OpenAIClient
from schemas import ExtraccionTecnica, ModelConfig, NivelCriticidad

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


# --- Prompt de extracción ---------------------------------------------------


def test_prompt_roles_and_variables():
    assert EXTRACTION_PROMPT.input_variables == ["texto"]
    assert set(EXTRACTION_PROMPT.partial_variables) == {"instrucciones_de_formato"}
    system, human = EXTRACTION_PROMPT.invoke({"texto": "Redis no responde"}).to_messages()
    assert (system.type, human.type) == ("system", "human")
    assert human.content == "<texto>\nRedis no responde\n</texto>"
    assert "Redis no responde" not in system.content


def test_prompt_explains_every_level_and_field():
    system = EXTRACTION_PROMPT.invoke({"texto": "x"}).to_messages()[0].content
    assert FORMAT_INSTRUCTIONS in system
    assert "{" not in system  # No quedó ninguna variable sin completar.
    assert all(f"- {level}: " in system for level in NivelCriticidad)
    assert all(f"- {field}: " in system for field in ExtraccionTecnica.model_fields)


@pytest.mark.parametrize(
    "text",
    ['{"level": "ERROR", "db": {"host": "pg-1"}}', "{texto} {instrucciones_de_formato} {x}", "}{"],
)
def test_prompt_keeps_braces_in_the_text(text):
    human = EXTRACTION_PROMPT.invoke({"texto": text}).to_messages()[1]
    assert human.content == f"<texto>\n{text}\n</texto>"


def test_prompt_format_instructions_can_be_replaced():
    messages = EXTRACTION_PROMPT.invoke(
        {"texto": "x", "instrucciones_de_formato": "Otro formato"}
    ).to_messages()
    assert messages[0].content.endswith("Otro formato")


def test_prompt_requires_the_text():
    with pytest.raises(KeyError, match="texto"):
        EXTRACTION_PROMPT.invoke({})


# --- Cadena de extracción ----------------------------------------------------

DATA = {
    "tecnologias": ["FastAPI", "Redis"],
    "nivel_de_criticidad": "alta",
    "resumen_tecnico": "API con caché en Redis.",
}
VALID = json.dumps(DATA)
TRUNCATED = {"openai": "length", "anthropic": "max_tokens"}


def _run_chain(model, text="Redis no responde"):
    return asyncio.run(build_chain(model).ainvoke({"texto": text}))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_chain_returns_validated_object(fake_chat_model, provider):
    model, requests = fake_chat_model(provider, {"content": VALID})
    result = _run_chain(model)
    assert isinstance(result, ExtraccionTecnica)
    assert result.model_dump(mode="json") == DATA
    assert len(requests) == 1
    # Se pide salida estructurada nativa y se envía el texto.
    body = requests[0]
    sent_format = (
        body["response_format"] if provider == "openai" else body["output_config"]["format"]
    )
    assert sent_format["type"] == "json_schema"
    assert "Redis no responde" in json.dumps(body["messages"], ensure_ascii=False)


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("content", [VALID[:30], VALID], ids=["json-cortado", "json-valido"])
def test_chain_rejects_truncated_response(fake_chat_model, provider, content):
    reason = TRUNCATED[provider]
    model, requests = fake_chat_model(provider, {"content": content, "reason": reason})
    with pytest.raises(IncompleteResponseError, match=reason):
        _run_chain(model)
    assert len(requests) == MAX_ATTEMPTS


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("content", "detail"),
    [
        ("{secreto", None),
        ("", None),
        ("null", None),
        (json.dumps({**DATA, "tecnologias": []}), "tecnologias"),
        (json.dumps({**DATA, "nivel_de_criticidad": "secreto"}), "nivel_de_criticidad"),
        (json.dumps({"tecnologias": ["secreto"]}), "resumen_tecnico"),
    ],
    ids=["no-json", "vacia", "null", "sin-tecnologias", "nivel-invalido", "campos-faltantes"],
)
def test_chain_rejects_invalid_format(fake_chat_model, provider, content, detail):
    model, requests = fake_chat_model(provider, {"content": content})
    with pytest.raises(InvalidFormatError) as excinfo:
        _run_chain(model)
    assert len(requests) == MAX_ATTEMPTS
    message = str(excinfo.value)
    assert "secreto" not in message  # No se filtran los valores recibidos.
    assert detail is None or detail in message


@pytest.mark.parametrize(
    ("provider", "response"),
    [
        ("openai", {"content": None, "refusal": "No puedo ayudar."}),
        ("openai", {"content": "", "reason": "content_filter"}),
        ("anthropic", {"content": "No puedo ayudar.", "reason": "refusal"}),
    ],
    ids=["openai-negativa", "openai-filtro", "anthropic-negativa"],
)
def test_chain_reports_refusal(fake_chat_model, provider, response):
    model, requests = fake_chat_model(provider, response)
    with pytest.raises(RefusedResponseError):
        _run_chain(model)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("provider", "status", "error"),
    [
        ("openai", 401, openai.AuthenticationError),
        ("openai", 400, openai.BadRequestError),
        ("openai", 429, openai.RateLimitError),
        ("anthropic", 401, anthropic.AuthenticationError),
        ("anthropic", 400, anthropic.BadRequestError),
        ("anthropic", 429, anthropic.RateLimitError),
    ],
)
def test_chain_propagates_api_errors_without_retrying(
    fake_chat_model, provider, status, error
):
    # El proveedor simulado tiene desactivados los reintentos del SDK.
    model, requests = fake_chat_model(provider, {"status": status})
    with pytest.raises(error):
        _run_chain(model)
    assert len(requests) == 1


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("failures", range(1, MAX_ATTEMPTS))
def test_chain_recovers_after_bad_responses(fake_chat_model, provider, failures):
    bad = [
        {"content": "{no es json"},
        {"content": VALID[:30], "reason": TRUNCATED[provider]},
    ][:failures]
    model, requests = fake_chat_model(provider, *bad, {"content": VALID})
    assert _run_chain(model).model_dump(mode="json") == DATA
    assert len(requests) == failures + 1


def test_retry_stops_when_a_later_error_is_permanent(fake_chat_model):
    model, requests = fake_chat_model("openai", {"content": "{no es json"}, {"status": 401})
    with pytest.raises(openai.AuthenticationError):
        _run_chain(model)
    assert len(requests) == 2


def test_at_least_one_retry_is_configured():
    assert MAX_ATTEMPTS >= 2
