"""Tests del script ``main.py``: códigos de salida con un proveedor simulado."""

import asyncio

import pytest

import main
from llm_manager import AsyncLLMManager

OPENAI_401 = {"error": {"message": "clave inválida", "type": "x", "code": "x"}}


def _run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["main.py", *args])
    return asyncio.run(main.main())


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [(200, 0), (401, 1)],
)
def test_exit_code_depends_on_api_result(monkeypatch, capsys, fake_provider, status, exit_code):
    client, requests = fake_provider("openai", status=status, error=OPENAI_401)
    monkeypatch.setattr(AsyncLLMManager, "get_client", lambda self: client)

    assert _run_main(monkeypatch, "--provider", "openai") == exit_code
    output = capsys.readouterr().out
    assert len(requests) == 2  # Modo normal y modo streaming.
    assert ("[Error]" in output) == (exit_code == 1)


@pytest.mark.parametrize(
    "args",
    [
        [],  # Sin --provider ni LLM_PROVIDER.
        ["--provider", "openai"],  # Proveedor válido pero sin OPENAI_API_KEY.
    ],
)
def test_config_error_returns_1(monkeypatch, capsys, args):
    assert _run_main(monkeypatch, *args) == 1
    assert "Error de configuración" in capsys.readouterr().err


def test_invalid_provider_argument_exits_with_2(monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run_main(monkeypatch, "--provider", "gemini")
    assert excinfo.value.code == 2
