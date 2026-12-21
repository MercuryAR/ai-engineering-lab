"""Script de validación del cliente LLM: prueba el modo normal y el streaming.

Envía la pregunta "¿Qué es la entropía?" al proveedor configurado en el
archivo ``.env`` (variable ``LLM_PROVIDER``) y muestra la respuesta de las dos
formas. Los errores de la API (API key inválida, cuota, red...) llegan como
mensajes controlados y no cortan el programa.

Salida: el texto del modelo y los encabezados de cada modo van a stdout; los
mensajes de error (``[Error] ...``, respuesta vacía y errores de
configuración) van a stderr. Así ``python modulo1.py > respuesta.txt`` guarda
solo la respuesta y los errores siguen viéndose en la terminal. El código de
salida es 0 si ambos modos respondieron bien y 1 si no. Uso::

    python modulo1.py
    python modulo1.py --provider anthropic
"""

import argparse
import asyncio
import contextlib
import sys

from base_client import BaseLLMClient
from llm_manager import AsyncLLMManager
from schemas import ChatMessage

QUESTION = "¿Qué es la entropía?"
EMPTY_ANSWER = "(El modelo no devolvió texto.)"

MESSAGES = [
    ChatMessage(
        role="system",
        content="Eres un asistente que responde en español de forma clara y breve.",
    ),
    ChatMessage(role="user", content=QUESTION),
]


def parse_args() -> argparse.Namespace:
    """Lee el argumento opcional ``--provider`` de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Prueba los modos normal y streaming del cliente LLM."
    )
    parser.add_argument(
        "--provider",
        type=str.lower,
        choices=sorted(AsyncLLMManager.PROVIDERS),
        help="proveedor a usar; si se omite, se toma LLM_PROVIDER del .env",
    )
    return parser.parse_args()


def print_error(message: str) -> None:
    """Escribe un mensaje de error en stderr.

    Antes vacía stdout para que, si ambas salidas van a la misma terminal o
    archivo (``2>&1``), el error aparezca después del texto ya impreso.
    """
    sys.stdout.flush()
    print(message, file=sys.stderr, flush=True)


async def run_normal(client: BaseLLMClient) -> bool:
    """Modo normal: espera la respuesta completa. Devuelve True si no hubo error.

    La respuesta va a stdout. Un mensaje ``[Error] ...`` o una respuesta
    vacía (``EMPTY_ANSWER``) son fallos y van a stderr.
    """
    print(f"\n=== Modo normal ({client.PROVIDER_NAME}) ===")
    answer = await client.generate(MESSAGES)
    if not answer.strip():
        print_error(EMPTY_ANSWER)
        return False
    if answer.startswith(BaseLLMClient.ERROR_PREFIX):
        print_error(answer)
        return False
    print(answer)
    return True


async def run_streaming(client: BaseLLMClient) -> bool:
    """Modo streaming: muestra cada fragmento al llegar. Devuelve True si no hubo error.

    Los fragmentos de texto van a stdout a medida que llegan. El fragmento de
    error (``[Error] ...``, que llega último y puede venir después de texto
    parcial) y el aviso de respuesta vacía van a stderr. Si ya se había
    impreso texto, primero se cierra esa línea en stdout para que el error
    no quede pegado a la respuesta.
    """
    print(f"\n=== Modo streaming ({client.PROVIDER_NAME}) ===")
    ok = True
    received_text = False
    line_open = False  # Hay texto en stdout sin salto de línea final.
    # aclosing() garantiza que el stream se cierre aunque se salga antes del bucle.
    async with contextlib.aclosing(client.stream(MESSAGES)) as fragments:
        async for fragment in fragments:
            if fragment.lstrip().startswith(BaseLLMClient.ERROR_PREFIX):
                ok = False
                if line_open:
                    print(flush=True)
                    line_open = False
                print_error(fragment.lstrip())
                continue
            if fragment.strip():
                received_text = True
            if fragment:
                print(fragment, end="", flush=True)
                line_open = not fragment.endswith("\n")
    if line_open:
        print(flush=True)
    if ok and not received_text:
        print_error(EMPTY_ANSWER)
        ok = False
    return ok


async def run(provider: str | None = None) -> bool:
    """Crea el cliente y ejecuta ambos modos. Devuelve True si todo salió bien.

    ``provider`` en ``None`` usa ``LLM_PROVIDER``. La usa también ``main.py``.
    """
    try:
        client = AsyncLLMManager(provider=provider).get_client()
    except ValueError as exc:
        # Falta el proveedor, no es válido o falta la API key: es un error de configuración.
        print(f"Error de configuración: {exc}", file=sys.stderr)
        print(
            "Crea un archivo .env junto a modulo1.py (puedes copiar .env.example) con "
            "LLM_PROVIDER=openai o LLM_PROVIDER=anthropic y la API key "
            "correspondiente (OPENAI_API_KEY o ANTHROPIC_API_KEY).",
            file=sys.stderr,
        )
        return False

    print(f"Pregunta: {QUESTION}")
    normal_ok = await run_normal(client)
    # El streaming se prueba siempre, aunque el modo normal haya fallado.
    streaming_ok = await run_streaming(client)
    return normal_ok and streaming_ok


async def main() -> int:
    """Ejecuta el script. Devuelve 0 si todo salió bien, 1 si no."""
    return 0 if await run(parse_args().provider) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
