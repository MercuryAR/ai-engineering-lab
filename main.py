"""Script de validación del cliente LLM: prueba el modo normal y el streaming.

Envía la pregunta "¿Qué es la entropía?" al proveedor configurado en el
archivo ``.env`` (variable ``LLM_PROVIDER``) y muestra la respuesta de las dos
formas. Los errores de la API (API key inválida, cuota, red...) llegan como
mensajes controlados y no cortan el programa. Uso::

    python main.py
    python main.py --provider anthropic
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


async def run_normal(client: BaseLLMClient) -> bool:
    """Modo normal: espera la respuesta completa. Devuelve True si no hubo error."""
    print(f"\n=== Modo normal ({client.PROVIDER_NAME}) ===")
    answer = await client.generate(MESSAGES)
    if not answer.strip():
        print(EMPTY_ANSWER)
        return False
    print(answer)
    return not answer.startswith(BaseLLMClient.ERROR_PREFIX)


async def run_streaming(client: BaseLLMClient) -> bool:
    """Modo streaming: muestra cada fragmento al llegar. Devuelve True si no hubo error."""
    print(f"\n=== Modo streaming ({client.PROVIDER_NAME}) ===")
    ok = True
    received_text = False
    # aclosing() garantiza que el stream se cierre aunque se salga antes del bucle.
    async with contextlib.aclosing(client.stream(MESSAGES)) as fragments:
        async for fragment in fragments:
            if fragment.lstrip().startswith(BaseLLMClient.ERROR_PREFIX):
                ok = False
            elif fragment.strip():
                received_text = True
            print(fragment, end="", flush=True)
    if ok and not received_text:
        print(EMPTY_ANSWER, end="")
        ok = False
    print()
    return ok


async def main() -> int:
    """Crea el cliente y ejecuta ambos modos. Devuelve 0 si todo salió bien, 1 si no."""
    args = parse_args()
    try:
        client = AsyncLLMManager(provider=args.provider).get_client()
    except ValueError as exc:
        # Falta el proveedor, no es válido o falta la API key: es un error de configuración.
        print(f"Error de configuración: {exc}", file=sys.stderr)
        print(
            "Crea un archivo .env junto a main.py (puedes copiar .env.example) con "
            "LLM_PROVIDER=openai o LLM_PROVIDER=anthropic y la API key "
            "correspondiente (OPENAI_API_KEY o ANTHROPIC_API_KEY).",
            file=sys.stderr,
        )
        return 1

    print(f"Pregunta: {QUESTION}")
    normal_ok = await run_normal(client)
    # El streaming se prueba siempre, aunque el modo normal haya fallado.
    streaming_ok = await run_streaming(client)
    return 0 if normal_ok and streaming_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
