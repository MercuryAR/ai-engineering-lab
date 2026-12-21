"""Tests del script ``modulo1.py`` con un proveedor simulado.

Cubren los códigos de salida y a qué salida va cada mensaje: el texto del
modelo a stdout y los mensajes de error a stderr.
"""

import asyncio

import httpx2
import pytest

import modulo1
from base_client import BaseLLMClient
from llm_manager import AsyncLLMManager

OPENAI_401 = {"error": {"message": "clave inválida", "type": "x", "code": "x"}}
ANTHROPIC_401 = {"type": "error", "error": {"type": "x", "message": "clave inválida"}}
API_401 = {"openai": OPENAI_401, "anthropic": ANTHROPIC_401}
PROVIDERS = ["openai", "anthropic"]


def _run_modulo1(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["modulo1.py", *args])
    return asyncio.run(modulo1.main())


def _use_client(monkeypatch, client):
    monkeypatch.setattr(AsyncLLMManager, "get_client", lambda self: client)


class ScriptedClient(BaseLLMClient):
    """Cliente mínimo que entrega fragmentos fijos, para casos difíciles de simular por HTTP."""

    PROVIDER_NAME = "Simulado"

    def __init__(self, answer, fragments):
        super().__init__()
        self.answer = answer
        self.fragments = fragments

    async def generate(self, messages, config=None):
        return self.answer

    async def stream(self, messages, config=None):
        for fragment in self.fragments:
            yield fragment


@pytest.mark.parametrize("provider", PROVIDERS)
def test_success_prints_text_to_stdout_and_nothing_to_stderr(
    monkeypatch, capsys, fake_provider, provider
):
    client, requests = fake_provider(provider, chunks=["Hola", " mundo"])
    _use_client(monkeypatch, client)

    assert _run_modulo1(monkeypatch, "--provider", provider) == 0
    captured = capsys.readouterr()
    assert len(requests) == 2  # Modo normal y modo streaming.
    assert captured.err == ""
    assert captured.out.count("Hola mundo") == 2  # Una vez por modo.
    assert "=== Modo normal" in captured.out
    assert "=== Modo streaming" in captured.out


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"status": 401}, "API key inválida"),
        ({"exc": httpx2.ConnectError("sin red")}, "error de red"),
    ],
    ids=["api-key-invalida", "sin-red"],
)
def test_api_errors_go_to_stderr_in_both_modes(
    monkeypatch, capsys, fake_provider, provider, kwargs, expected
):
    if "status" in kwargs:
        kwargs = {**kwargs, "error": API_401[provider]}
    client, requests = fake_provider(provider, **kwargs)
    _use_client(monkeypatch, client)

    assert _run_modulo1(monkeypatch, "--provider", provider) == 1
    captured = capsys.readouterr()
    assert len(requests) == 2  # Se intentaron ambos modos.
    assert "[Error]" not in captured.out
    error_lines = [line for line in captured.err.splitlines() if line.startswith("[Error]")]
    assert len(error_lines) == 2  # Un mensaje por modo, cada uno en su propia línea.
    assert all(expected in line for line in error_lines)
    # Los encabezados siguen en stdout.
    assert "=== Modo normal" in captured.out
    assert "=== Modo streaming" in captured.out


def test_stream_error_after_partial_text(capsys):
    client = ScriptedClient(
        answer="Hola",
        fragments=["La ", "entropía", "\n[Error] Simulado: error de red: corte."],
    )
    assert asyncio.run(modulo1.run_streaming(client)) is False
    captured = capsys.readouterr()
    # El texto parcial queda en stdout, con su línea cerrada.
    assert captured.out.endswith("La entropía\n")
    assert "[Error]" not in captured.out
    # El error va a stderr, en su propia línea y sin el salto inicial.
    assert captured.err == "[Error] Simulado: error de red: corte.\n"


@pytest.mark.parametrize("answer", ["", "   "])
def test_empty_answer_goes_to_stderr(capsys, answer):
    client = ScriptedClient(answer=answer, fragments=[answer])
    assert asyncio.run(modulo1.run_normal(client)) is False
    assert asyncio.run(modulo1.run_streaming(client)) is False
    captured = capsys.readouterr()
    assert modulo1.EMPTY_ANSWER not in captured.out
    assert captured.err.count(modulo1.EMPTY_ANSWER) == 2


@pytest.mark.parametrize(
    "args",
    [
        [],  # Sin --provider ni LLM_PROVIDER.
        ["--provider", "openai"],  # Proveedor válido pero sin OPENAI_API_KEY.
    ],
)
def test_config_error_returns_1(monkeypatch, capsys, args):
    assert _run_modulo1(monkeypatch, *args) == 1
    assert "Error de configuración" in capsys.readouterr().err


def test_invalid_provider_argument_exits_with_2(monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run_modulo1(monkeypatch, "--provider", "gemini")
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_MAX_RETRIES", "abc"),
        ("LLM_TIMEOUT", "0"),
        ("LLM_MAX_CONVERSATION_TOKENS", "-5"),
    ],
)
def test_invalid_limit_env_var_is_config_error(monkeypatch, capsys, name, value):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-no-real")
    monkeypatch.setenv(name, value)
    assert _run_modulo1(monkeypatch, "--provider", "openai") == 1
    err = capsys.readouterr().err
    assert "Error de configuración" in err
    assert name in err
