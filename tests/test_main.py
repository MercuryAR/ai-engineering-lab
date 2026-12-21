"""Tests de ``main.py``: ejecuta todos los módulos en orden, sin red."""

import asyncio
import json

import pytest

import chain
import main
from llm_manager import AsyncLLMManager

EXTRACTION = {
    "tecnologias": ["Redis"],
    "nivel_de_criticidad": "baja",
    "resumen_tecnico": "Caché en Redis.",
}
PROVIDERS = ["openai", "anthropic"]


def _run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["main.py", *args])
    return asyncio.run(main.main())


def _fake_module(calls, name, result):
    async def run(provider):
        calls.append((name, provider))
        if isinstance(result, Exception):
            raise result
        return result

    return name, run


@pytest.mark.parametrize("provider", PROVIDERS)
def test_runs_both_modules_with_the_same_provider(
    monkeypatch, capsys, fake_provider, fake_chat_model, provider
):
    client, module1_requests = fake_provider(provider, chunks=["Hola"])
    model, module2_requests = fake_chat_model(provider, {"content": json.dumps(EXTRACTION)})
    used = []
    monkeypatch.setattr(AsyncLLMManager, "get_client", lambda self: client)
    monkeypatch.setattr(chain, "create_chat_model", lambda name: used.append(name) or model)

    assert _run_main(monkeypatch, "--provider", provider) == 0
    output = capsys.readouterr().out
    assert (len(module1_requests), len(module2_requests)) == (2, 3)
    assert set(used) == {provider}
    # Módulo 1, módulo 2 y resumen, en ese orden.
    parts = ["Módulo 1", "=== Modo streaming", "Módulo 2", '"tecnologias"', "Resumen"]
    positions = [output.index(part) for part in parts]
    assert positions == sorted(positions)
    assert output.count("OK    Módulo") == 2


@pytest.mark.parametrize("failure", [False, RuntimeError("falla interna")])
def test_a_failing_module_does_not_stop_the_others(monkeypatch, capsys, failure):
    calls = []
    modules = (_fake_module(calls, "A", failure), _fake_module(calls, "B", True))
    monkeypatch.setattr(main, "MODULES", modules)

    assert _run_main(monkeypatch, "--provider", "openai") == 1
    assert calls == [("A", "openai"), ("B", "openai")]
    captured = capsys.readouterr()
    assert "FALLÓ A" in captured.out
    assert "OK    B" in captured.out
    assert "Traceback" not in captured.err
    if isinstance(failure, Exception):
        assert "[Error] RuntimeError: falla interna" in captured.err


def test_provider_is_optional(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "MODULES", (_fake_module(calls, "A", True),))
    assert _run_main(monkeypatch) == 0
    assert calls == [("A", None)]


def test_missing_configuration_returns_1(monkeypatch, capsys):
    assert _run_main(monkeypatch) == 1
    captured = capsys.readouterr()
    assert captured.err.count("Error de configuración") == len(main.MODULES)
    assert captured.out.count("FALLÓ") == len(main.MODULES)


def test_invalid_provider_argument_exits_with_2(monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run_main(monkeypatch, "--provider", "gemini")
    assert excinfo.value.code == 2
