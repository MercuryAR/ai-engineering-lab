"""Tests del script ``experimento_temperature.py`` con el proveedor simulado (sin red)."""

import asyncio

import experimento_temperature as exp


def test_run_experiment_sends_each_temperature(fake_provider):
    client, requests = fake_provider("openai", chunks=("Canberra.", " Café Eucalipto."))
    results = asyncio.run(
        exp.run_experiment(client, repetitions=2, model=None, max_tokens=50)
    )
    sent = [body["temperature"] for body in requests]
    assert sent == [t for t in exp.TEMPERATURES for _ in range(2)]
    assert all(body["max_completion_tokens"] == 50 for body in requests)
    first = results[0]
    assert (first.identical, first.mean_words, first.fact_hits) == (True, 3, 2)
    table = exp.format_table(results)
    assert table.count("\n") == len(exp.TEMPERATURES) + 1
    assert "| 0.0 | sí | sí | 3.0 | 25.0 | 2/2 | 0 |" in table


def test_run_experiment_stops_on_first_error(fake_provider):
    error = {"error": {"message": "Unsupported value: 'temperature'"}}
    client, requests = fake_provider("openai", status=400, error=error)
    results = asyncio.run(
        exp.run_experiment(client, repetitions=2, model=None, max_tokens=50)
    )
    assert len(requests) == 1
    assert len(results) == 1 and results[0].identical is None
    assert "temperature" in results[0].errors[0]
    assert "| 0.0 | n/d | n/d | n/d | n/d | 0/0 | 1 |" in exp.format_table(results)


def test_identical_ignoring_spaces_only_ignores_whitespace():
    same = exp.TemperatureResult(0.0, responses=["Canberra.  \nCafé.", "Canberra. Café."])
    assert (same.identical, same.identical_ignoring_spaces) == (False, True)
    other = exp.TemperatureResult(1.0, responses=["Canberra. Café A.", "Canberra. Café B."])
    assert other.identical_ignoring_spaces is False
