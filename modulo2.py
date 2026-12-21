"""Script del Módulo 2: prueba el pipeline de extracción técnica con textos de ejemplo.

Ejecuta ``process_text()`` sobre tres textos inventados: una descripción de
arquitectura, un log de error y un texto ambiguo que no nombra ninguna
tecnología (prueba de estrés).

Salida: los encabezados y el resultado de cada texto, en JSON, van a stdout;
los logs de cada intento y los errores van a stderr. En la prueba de estrés
también es correcto que el pipeline rechace el resultado, porque el esquema
pide al menos una tecnología. El código de salida es 0 si todos los textos
dieron un resultado esperado y 1 si no. Hace llamadas reales y pagas. Uso::

    python modulo2.py
    python modulo2.py --provider anthropic
"""

import argparse
import asyncio
import logging
import sys
from dataclasses import dataclass

from chain import ExtractionError, NoTechnologiesError, process_text
from llm_manager import AsyncLLMManager


@dataclass(frozen=True)
class Example:
    """Texto de ejemplo; ``may_lack_technologies`` admite que no nombre ninguna."""

    title: str
    text: str
    may_lack_technologies: bool = False


EXAMPLES = (
    Example(
        "Descripción de arquitectura",
        "La plataforma de pedidos expone una API en FastAPI detrás de Nginx. Las sesiones y "
        "el catálogo se guardan en caché en Redis y los pedidos se persisten en PostgreSQL. "
        "Los eventos se publican en Kafka y los servicios corren en Kubernetes.",
    ),
    Example(
        "Log de error",
        "2026-03-14 02:17:45 ERROR [pagos] psycopg.OperationalError: connection to server at "
        '"pg-primary" failed: FATAL: remaining connection slots are reserved\n'
        "2026-03-14 02:17:46 ERROR [pagos] Redis timeout después de 5000 ms, sin caché\n"
        "2026-03-14 02:17:50 CRITICAL [pagos] servicio caído: 0 de 6 instancias disponibles, "
        "se rechazan todos los cobros",
    ),
    Example(
        "Texto ambiguo (prueba de estrés)",
        "Desde ayer la cosa anda rara: a veces tarda, a veces no. Alguien tocó algo pero nadie "
        "sabe bien qué. Habría que mirarlo en algún momento.",
        may_lack_technologies=True,
    ),
)


def parse_args() -> argparse.Namespace:
    """Lee el argumento opcional ``--provider`` de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Prueba el pipeline de extracción técnica con textos de ejemplo."
    )
    parser.add_argument(
        "--provider",
        type=str.lower,
        choices=sorted(AsyncLLMManager.PROVIDERS),
        help="proveedor a usar; si se omite, se toma LLM_PROVIDER del .env",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """Muestra en stderr los logs del pipeline y los reintentos de los SDK.

    De las demás librerías, solo los avisos.
    """
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(message)s")
    # En nivel INFO, estos módulos de los SDK solo registran sus reintentos.
    for name in ("chain", "openai._base_client", "anthropic._base_client"):
        logging.getLogger(name).setLevel(logging.INFO)


async def run_example(example: Example, provider: str | None) -> bool:
    """Procesa un texto y muestra el resultado. Devuelve True si fue el esperado.

    Los ``ValueError`` de configuración se propagan: afectan a todos los textos.
    """
    print(f"\n=== {example.title} ===\n{example.text}\n", flush=True)
    try:
        result = await process_text(example.text, provider=provider)
    except ExtractionError as exc:
        sys.stdout.flush()
        if example.may_lack_technologies and isinstance(exc, NoTechnologiesError):
            print(f"Rechazado por el validador, como se esperaba: {exc}", flush=True)
            return True
        print(f"[Error] {exc}", file=sys.stderr, flush=True)
        return False
    print(result.model_dump_json(indent=2), flush=True)
    return True


async def run(provider: str | None = None) -> bool:
    """Procesa todos los ejemplos, uno por uno. Devuelve True si todo salió bien.

    ``provider`` en ``None`` usa ``LLM_PROVIDER``. La usa también ``main.py``.
    """
    configure_logging()
    try:
        # En orden y no en paralelo, para que cada log quede junto a su texto.
        results = [await run_example(example, provider) for example in EXAMPLES]
    except ValueError as exc:
        # Falta el proveedor, no es válido o falta la API key: es un error de configuración.
        print(f"Error de configuración: {exc}", file=sys.stderr)
        return False
    return all(results)


async def main() -> int:
    """Ejecuta el script. Devuelve 0 si todo salió bien, 1 si no."""
    return 0 if await run(parse_args().provider) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
