"""Experimento: efecto de ``temperature`` en las respuestas de OpenAI.

Envía el mismo prompt (una parte factual y una creativa) al ``OpenAIClient``
del proyecto, creado con ``AsyncLLMManager``, para cada valor de
``temperature`` en ``TEMPERATURES`` y repite cada llamada ``--repeticiones``
veces. Para cada temperatura muestra una tabla con:

- si las repeticiones dieron exactamente el mismo texto (determinismo), y si
  coinciden al ignorar diferencias de espacios y saltos de línea;
- la longitud media en palabras y en caracteres;
- cuántas respuestas contienen el dato factual esperado (``EXPECTED_FACT``),
  como indicador mínimo de coherencia.

Hace llamadas reales y pagas a la API: ``len(TEMPERATURES) * repeticiones``
como máximo. Si una llamada devuelve un error controlado (por ejemplo, el
modelo rechaza ``temperature``), el experimento se detiene para no gastar
más llamadas, salvo que se use ``--seguir-con-errores``. La clave se toma de
``OPENAI_API_KEY`` (vía ``.env``); el script no la imprime ni la guarda.

Importar este módulo no hace llamadas de red ni lee el ``.env``. Uso::

    python experimento_temperature.py
    python experimento_temperature.py --repeticiones 3 --model gpt-5.4-mini
    python experimento_temperature.py --salida /tmp/temperature.json

Las respuestas completas solo se escriben si se indica ``--salida``; conviene
guardarlas fuera del repositorio.
"""

import argparse
import asyncio
import json
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from base_client import BaseLLMClient
from llm_manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

PROVIDER = "openai"
"""Proveedor fijo: ``AnthropicClient`` ignora ``temperature`` (ver README)."""

TEMPERATURES = (0.0, 0.3, 0.7, 1.0, 1.5, 2.0)
"""Valores de ``temperature`` a comparar (todo el rango admitido por ``ModelConfig``)."""

DEFAULT_REPETITIONS = 2
DEFAULT_MAX_TOKENS = 250

EXPECTED_FACT = "canberra"
"""Texto que una respuesta coherente debería contener (comparación sin mayúsculas)."""

MESSAGES = [
    ChatMessage(
        role="system",
        content="Eres un asistente que responde en español de forma breve.",
    ),
    ChatMessage(
        role="user",
        content=(
            "Responde en dos frases. Primero: ¿cuál es la capital de Australia? "
            "Después: inventa un nombre original para una cafetería en esa ciudad "
            "y explica el nombre."
        ),
    ),
]


@dataclass
class TemperatureResult:
    """Resumen de las repeticiones hechas con una misma ``temperature``."""

    temperature: float
    responses: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def identical(self) -> bool | None:
        """True si todas las respuestas son iguales; None si hay menos de dos."""
        if len(self.responses) < 2:
            return None
        return len(set(self.responses)) == 1

    @property
    def identical_ignoring_spaces(self) -> bool | None:
        """Como ``identical``, pero sin contar diferencias de espacios y saltos de línea."""
        if len(self.responses) < 2:
            return None
        return len({" ".join(text.split()) for text in self.responses}) == 1

    @property
    def mean_words(self) -> float | None:
        """Longitud media en palabras (None si no hay respuestas)."""
        if not self.responses:
            return None
        return statistics.mean(len(text.split()) for text in self.responses)

    @property
    def mean_chars(self) -> float | None:
        """Longitud media en caracteres (None si no hay respuestas)."""
        if not self.responses:
            return None
        return statistics.mean(len(text) for text in self.responses)

    @property
    def fact_hits(self) -> int:
        """Cuántas respuestas contienen ``EXPECTED_FACT``."""
        return sum(EXPECTED_FACT in text.lower() for text in self.responses)


def is_error(answer: str) -> bool:
    """Indica si ``generate()`` devolvió un error controlado o una respuesta vacía."""
    return not answer.strip() or answer.startswith(BaseLLMClient.ERROR_PREFIX)


def format_table(results: list[TemperatureResult]) -> str:
    """Arma una tabla Markdown con el resumen de cada temperatura."""
    yes_no = {True: "sí", False: "no", None: "n/d"}
    lines = [
        "| temperature | ¿repeticiones idénticas? | ¿idénticas sin contar espacios? "
        "| palabras (media) | caracteres (media) | contiene el dato | errores |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        words = f"{result.mean_words:.1f}" if result.mean_words is not None else "n/d"
        chars = f"{result.mean_chars:.1f}" if result.mean_chars is not None else "n/d"
        lines.append(
            f"| {result.temperature} | {yes_no[result.identical]} "
            f"| {yes_no[result.identical_ignoring_spaces]} | {words} | {chars} "
            f"| {result.fact_hits}/{len(result.responses)} | {len(result.errors)} |"
        )
    return "\n".join(lines)


async def run_experiment(
    client: BaseLLMClient,
    *,
    repetitions: int,
    model: str | None,
    max_tokens: int,
    stop_on_error: bool = True,
) -> list[TemperatureResult]:
    """Ejecuta las llamadas en secuencia y devuelve un resultado por temperatura.

    Hace como máximo ``len(TEMPERATURES) * repetitions`` llamadas a
    ``client.generate``. Con ``stop_on_error`` se detiene en el primer error
    controlado y devuelve lo obtenido hasta ese momento.
    """
    results = []
    for temperature in TEMPERATURES:
        config = ModelConfig(model=model, temperature=temperature, max_tokens=max_tokens)
        result = TemperatureResult(temperature=temperature)
        results.append(result)
        for _ in range(repetitions):
            answer = await client.generate(MESSAGES, config=config)
            if is_error(answer):
                result.errors.append(answer or "(respuesta vacía)")
                if stop_on_error:
                    return results
            else:
                result.responses.append(answer)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Lee las opciones de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Compara respuestas de OpenAI con distintos valores de temperature."
    )
    parser.add_argument(
        "--repeticiones",
        type=int,
        default=DEFAULT_REPETITIONS,
        help=f"llamadas por temperatura (por defecto {DEFAULT_REPETITIONS})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="modelo de OpenAI; si se omite, se usa el del cliente (OpenAIClient.DEFAULT_MODEL)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"máximo de tokens por respuesta (por defecto {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=None,
        help="archivo JSON donde guardar las respuestas completas (mejor fuera del repo)",
    )
    parser.add_argument(
        "--seguir-con-errores",
        action="store_true",
        help="no detenerse en el primer error (puede gastar todas las llamadas)",
    )
    args = parser.parse_args(argv)
    if args.repeticiones < 1 or args.max_tokens < 1:
        parser.error("--repeticiones y --max-tokens deben ser mayores que 0")
    return args


async def main(argv: list[str] | None = None) -> int:
    """Corre el experimento e imprime la tabla. Devuelve 0 si no hubo errores."""
    args = parse_args(argv)
    try:
        client = AsyncLLMManager(provider=PROVIDER).get_client()
    except ValueError as exc:
        print(f"Error de configuración: {exc}", file=sys.stderr)
        return 1

    model = args.model or client.DEFAULT_MODEL
    print(f"Modelo: {model} | repeticiones: {args.repeticiones} | max_tokens: {args.max_tokens}")
    results = await run_experiment(
        client,
        repetitions=args.repeticiones,
        model=args.model,
        max_tokens=args.max_tokens,
        stop_on_error=not args.seguir_con_errores,
    )

    for result in results:
        print(f"\n--- temperature={result.temperature} ---")
        for index, text in enumerate(result.responses, start=1):
            print(f"[{index}] {text}")
        for error in result.errors:
            print(f"[error] {error}")
    print()
    print(format_table(results))

    if args.salida is not None:
        data = {"model": model, "max_tokens": args.max_tokens,
                "results": [asdict(result) for result in results]}
        args.salida.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nRespuestas guardadas en {args.salida}")

    return 1 if any(result.errors for result in results) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
