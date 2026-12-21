"""Tests del script ``modulo2.py`` con un proveedor simulado."""

import asyncio
import json
import os
import subprocess
import sys

import pytest

import chain
import modulo2

DATA = {
    "tecnologias": ["FastAPI", "Redis"],
    "nivel_de_criticidad": "baja",
    "resumen_tecnico": "API con caché.",
}
VALID = {"content": json.dumps(DATA)}
NO_TECH = {"content": json.dumps({**DATA, "tecnologias": []})}
BAD_FORMAT = {"content": "{no es json"}
PROVIDERS = ["openai", "anthropic"]


@pytest.fixture
def run_modulo2(monkeypatch, capsys, fake_chat_model):
    """Ejecuta el script con respuestas simuladas y devuelve (código, salida, solicitudes)."""

    def run(provider, *responses):
        model, requests = fake_chat_model(provider, *responses)
        monkeypatch.setattr(chain, "create_chat_model", lambda name: model)
        monkeypatch.setattr("sys.argv", ["modulo2.py", "--provider", provider])
        code = asyncio.run(modulo2.main())
        return code, capsys.readouterr(), requests

    return run


@pytest.mark.parametrize("provider", PROVIDERS)
def test_prints_one_json_per_example(run_modulo2, provider):
    code, output, requests = run_modulo2(provider, VALID)
    assert code == 0
    assert len(requests) == len(modulo2.EXAMPLES) == 3
    assert output.out.count(json.dumps(DATA, indent=2, ensure_ascii=False)) == 3
    assert all(f"=== {example.title} ===" in output.out for example in modulo2.EXAMPLES)
    assert "[Error]" not in output.err


def test_rejected_stress_text_is_an_expected_result(run_modulo2):
    code, output, requests = run_modulo2("openai", VALID, VALID, NO_TECH)
    assert code == 0
    assert len(requests) == 3  # No se reintenta.
    assert "Rechazado por el validador, como se esperaba" in output.out


def test_rejected_normal_text_is_a_failure_but_continues(run_modulo2):
    code, output, requests = run_modulo2("openai", NO_TECH, VALID)
    assert code == 1
    assert len(requests) == 3  # Sigue con los otros textos.
    assert output.err.count("[Error]") == 1


def test_bad_format_is_a_failure_even_in_the_stress_text(run_modulo2):
    code, output, requests = run_modulo2("openai", VALID, VALID, BAD_FORMAT)
    assert code == 1
    assert len(requests) == 2 + chain.MAX_ATTEMPTS
    assert output.err.count("[Error]") == 1


@pytest.mark.parametrize("provider", PROVIDERS)
def test_api_error_is_a_failure_even_in_the_stress_text(run_modulo2, provider):
    code, output, _ = run_modulo2(provider, {"status": 401})
    assert code == 1
    assert output.err.count("[Error]") == 3
    assert "API key inválida" in output.err
    assert "Traceback" not in output.err


def test_damaged_response_is_not_a_configuration_error(run_modulo2):
    code, output, requests = run_modulo2("openai", {"raw": b"{roto"}, VALID)
    assert code == 1
    assert len(requests) == 3  # Sigue con los otros textos.
    assert output.err.count("[Error]") == 1
    assert "Error de configuración" not in output.err


def test_logging_shows_attempts_and_sdk_retries_but_no_debug():
    # En un proceso aparte: ``basicConfig`` no hace nada si pytest ya configuró logging.
    code = (
        "import logging, modulo2\n"
        "modulo2.configure_logging()\n"
        "for name in ('chain', 'openai._base_client', 'anthropic._base_client', 'httpx2'):\n"
        "    logging.getLogger(name).info('info %s', name)\n"
        "    logging.getLogger(name).debug('debug %s', name)\n"
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    shown = [line.split()[-1] for line in result.stderr.splitlines()]
    assert shown == ["chain", "openai._base_client", "anthropic._base_client"]
    assert "debug" not in result.stderr


def test_missing_api_key_returns_1(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["modulo2.py", "--provider", "openai"])
    assert asyncio.run(modulo2.main()) == 1
    assert "Error de configuración: Falta la API key" in capsys.readouterr().err


def test_invalid_provider_argument_exits_with_2(monkeypatch):
    monkeypatch.setattr("sys.argv", ["modulo2.py", "--provider", "gemini"])
    with pytest.raises(SystemExit) as excinfo:
        asyncio.run(modulo2.main())
    assert excinfo.value.code == 2
