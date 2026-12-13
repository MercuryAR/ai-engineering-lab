"""Fixtures compartidas por los tests.

Todos los tests corren sin red ni claves reales: el entorno se aísla de forma
automática y los clientes usan un transporte HTTP simulado
(``httpx2.MockTransport``) que responde como lo haría cada proveedor.
"""

import json
import os
import socket

import httpx2
import pytest

import llm_manager
from anthropic_client import AnthropicClient
from openai_client import OpenAIClient
from schemas import ChatMessage

CLIENTS = {"openai": OpenAIClient, "anthropic": AnthropicClient}
DUMMY_KEY = "test-key-no-real"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Aísla cada test del entorno real de la máquina.

    - Borra las variables ``OPENAI_*``, ``ANTHROPIC_*`` y ``LLM_PROVIDER``.
    - Usa una carpeta personal (``HOME``) vacía, para que el SDK de Anthropic
      no encuentre perfiles ni credenciales locales del usuario.
    - Evita que ``load_dotenv()`` lea un ``.env`` real.
    - Bloquea las conexiones de red reales: si algo intenta salir, el test falla.
    """
    for name in list(os.environ):
        if name.startswith(("OPENAI_", "ANTHROPIC_")) or name == "LLM_PROVIDER":
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_manager, "load_dotenv", lambda *args, **kwargs: False)

    def blocked(*args, **kwargs):
        raise RuntimeError("Conexión de red real bloqueada en los tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture
def dummy_key():
    """Clave ficticia con la que se crean los clientes simulados."""
    return DUMMY_KEY


@pytest.fixture
def messages():
    """Conversación mínima válida: un mensaje system y uno user."""
    return [
        ChatMessage(role="system", content="Responde breve."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]


# --- Respuestas simuladas de cada proveedor --------------------------------


def _sse(events):
    """Arma una respuesta Server-Sent Events a partir de pares (evento, datos)."""
    lines = []
    for event, data in events:
        if event:
            lines.append(f"event: {event}")
        lines.append(f"data: {data if isinstance(data, str) else json.dumps(data)}")
        lines.append("")
    body = ("\n".join(lines) + "\n").encode()
    return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})


def _openai_success(chunks, stream):
    if not stream:
        return httpx2.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "".join(chunks)},
            }],
        })
    events = [
        (None, {
            "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        })
        for text in chunks
    ]
    return _sse([*events, (None, "[DONE]")])


def _anthropic_success(chunks, stream):
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    if not stream:
        message["content"] = [{"type": "text", "text": "".join(chunks)}]
        message["stop_reason"] = "end_turn"
        return httpx2.Response(200, json=message)
    deltas = [
        ("content_block_delta",
         {"type": "content_block_delta", "index": 0,
          "delta": {"type": "text_delta", "text": text}})
        for text in chunks
    ]
    return _sse([
        ("message_start", {"type": "message_start", "message": message}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        *deltas,
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta",
                           "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": len(chunks)}}),
        ("message_stop", {"type": "message_stop"}),
    ])


SUCCESS = {"openai": _openai_success, "anthropic": _anthropic_success}


@pytest.fixture
def fake_provider():
    """Fábrica de clientes reales conectados a un proveedor simulado.

    ``fake_provider(provider, chunks=..., status=..., error=..., exc=...)``
    devuelve ``(client, requests)``: ``client`` es un ``OpenAIClient`` o
    ``AnthropicClient`` con clave ficticia y sin reintentos, y ``requests`` es
    la lista de cuerpos JSON que recibió el proveedor simulado.

    - Con ``status=200`` responde ``chunks`` (completo o en streaming, según
      lo que pida la solicitud).
    - Con otro ``status`` responde ese error HTTP con el cuerpo ``error``.
    - Con ``exc`` lanza esa excepción de transporte (p. ej., error de conexión).
    """

    def factory(provider, *, chunks=("Hola", " mundo"), status=200, error=None, exc=None):
        requests = []

        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if exc is not None:
                raise exc
            if status != 200:
                return httpx2.Response(status, json=error or {})
            return SUCCESS[provider](list(chunks), stream=bool(body.get("stream")))

        client = CLIENTS[provider](api_key=DUMMY_KEY)
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        # with_options() es la API pública del SDK para cambiar el cliente HTTP.
        client._client = client._client.with_options(http_client=http_client, max_retries=0)
        return client, requests

    return factory
