"""Ejecuta todos los módulos completos del proyecto, uno tras otro.

Cada módulo del curso tiene su propio script (``modulo1.py``, ``modulo2.py``...),
que también se puede ejecutar por separado. Para sumar uno nuevo alcanza con
agregarlo a ``MODULES``.

Si un módulo falla se continúa con los siguientes y al final se muestra un
resumen. El código de salida es 0 si todos salieron bien y 1 si no. Hace
llamadas reales y pagas al proveedor. Uso::

    python main.py
    python main.py --provider anthropic
"""

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable

import modulo1
import modulo2
from llm_manager import AsyncLLMManager

MODULES: tuple[tuple[str, Callable[[str | None], Awaitable[bool]]], ...] = (
    ("Módulo 1: cliente de LLM asíncrono", modulo1.run),
    ("Módulo 2: pipeline de extracción técnica", modulo2.run),
)
"""Título y función de cada módulo: recibe el proveedor y devuelve si salió bien."""


def parse_args() -> argparse.Namespace:
    """Lee el argumento opcional ``--provider`` de la línea de comandos."""
    parser = argparse.ArgumentParser(description="Ejecuta todos los módulos del proyecto.")
    parser.add_argument(
        "--provider",
        type=str.lower,
        choices=sorted(AsyncLLMManager.PROVIDERS),
        help="proveedor a usar en todos los módulos; si se omite, se toma LLM_PROVIDER del .env",
    )
    return parser.parse_args()


async def main() -> int:
    """Ejecuta cada módulo de ``MODULES``. Devuelve 0 si todos salieron bien, 1 si no."""
    args = parse_args()
    results = []
    for title, run in MODULES:
        print(f"\n######## {title} ########", flush=True)
        try:
            ok = await run(args.provider)
        except Exception as exc:
            # Un error inesperado en un módulo no impide ejecutar los demás.
            sys.stdout.flush()
            print(f"[Error] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            ok = False
        results.append((title, ok))

    print("\n######## Resumen ########")
    for title, ok in results:
        print(f"{'OK   ' if ok else 'FALLÓ'} {title}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
