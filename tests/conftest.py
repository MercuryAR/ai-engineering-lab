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

import chain
import llm_manager
from anthropic_client import AnthropicClient
from openai_client import OpenAIClient
from schemas import ChatMessage

CLIENTS = {"openai": OpenAIClient, "anthropic": AnthropicClient}
DUMMY_KEY = "test-key-no-real"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Aísla cada test del entorno real de la máquina.

    - Borra las variables ``OPENAI_*``, ``ANTHROPIC_*`` y ``LLM_*`` (proveedor,
      reintentos, tiempo de espera y límite de tokens), y las de trazas de
      LangSmith (``LANGSMITH_*`` y ``LANGCHAIN_*``).
    - Usa una carpeta personal (``HOME``) vacía, para que el SDK de Anthropic
      no encuentre perfiles ni credenciales locales del usuario.
    - Evita que ``load_dotenv()`` lea un ``.env`` real.
    - Bloquea las conexiones de red reales: si algo intenta salir, el test falla.
    """
    for name in list(os.environ):
        if name.startswith(("OPENAI_", "ANTHROPIC_", "LLM_", "LANGSMITH_", "LANGCHAIN_")):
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

DEFAULT_USAGE = (10, 5)
"""Uso de tokens (entrada, salida) que informa por defecto el proveedor simulado."""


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


def _openai_usage(usage):
    prompt, completion = usage
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


def _openai_success(chunks, body, usage):
    if not body.get("stream"):
        response = {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "".join(chunks)},
            }],
        }
        if usage is not None:
            response["usage"] = _openai_usage(usage)
        return httpx2.Response(200, json=response)
    chunk = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    events = [
        (None, {**chunk,
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})
        for text in chunks
    ]
    # Como la API real: el uso llega en un fragmento final sin choices, solo si se pidió.
    if usage is not None and (body.get("stream_options") or {}).get("include_usage"):
        events.append((None, {**chunk, "choices": [], "usage": _openai_usage(usage)}))
    return _sse([*events, (None, "[DONE]")])


def _anthropic_success(chunks, body, usage):
    stream = bool(body.get("stream"))
    input_tokens, output_tokens = usage if usage is not None else (None, None)
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
    }
    if not stream:
        message["content"] = [{"type": "text", "text": "".join(chunks)}]
        message["stop_reason"] = "end_turn"
        if usage is None:
            del message["usage"]
        else:
            message["usage"]["output_tokens"] = output_tokens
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
                           "usage": {"output_tokens": output_tokens}}),
        ("message_stop", {"type": "message_stop"}),
    ])


SUCCESS = {"openai": _openai_success, "anthropic": _anthropic_success}


@pytest.fixture
def fake_provider():
    """Fábrica de clientes reales conectados a un proveedor simulado.

    ``fake_provider(provider, chunks=..., status=..., error=..., exc=...,
    usage=..., **client_kwargs)`` devuelve ``(client, requests)``: ``client``
    es un ``OpenAIClient`` o ``AnthropicClient`` con clave ficticia y sin
    reintentos (creado con ``client_kwargs``, p. ej.
    ``max_conversation_tokens``), y ``requests`` es la lista de cuerpos JSON
    que recibió el proveedor simulado.

    - Con ``status=200`` responde ``chunks`` (completo o en streaming, según
      lo que pida la solicitud) e informa ``usage`` como
      ``(tokens de entrada, tokens de salida)``. Con ``usage=None`` no
      informa el uso (en el stream de Anthropic, que siempre lo trae, los
      conteos llegan en ``null``).
    - Con otro ``status`` responde ese error HTTP con el cuerpo ``error``.
    - Con ``exc`` lanza esa excepción de transporte (p. ej., error de conexión).
    """

    def factory(
        provider,
        *,
        chunks=("Hola", " mundo"),
        status=200,
        error=None,
        exc=None,
        usage=DEFAULT_USAGE,
        **client_kwargs,
    ):
        requests = []

        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if exc is not None:
                raise exc
            if status != 200:
                return httpx2.Response(status, json=error or {})
            return SUCCESS[provider](list(chunks), body, usage)

        client = CLIENTS[provider](api_key=DUMMY_KEY, **client_kwargs)
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        # with_options() es la API pública del SDK para cambiar el cliente HTTP.
        client._client = client._client.with_options(http_client=http_client, max_retries=0)
        return client, requests

    return factory


# --- Modelos de chat de LangChain simulados ----------------------------------


def _structured_response(provider, content, reason, refusal):
    """Respuesta completa (sin streaming) con el motivo de corte indicado."""
    if provider == "openai":
        return {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0, "finish_reason": reason or "stop",
                "message": {"role": "assistant", "content": content, "refusal": refusal},
            }],
            "usage": _openai_usage(DEFAULT_USAGE),
        }
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [{"type": "text", "text": content}] if content else [],
        "stop_reason": reason or "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": DEFAULT_USAGE[0], "output_tokens": DEFAULT_USAGE[1]},
    }


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    """Quita la espera entre reintentos de la cadena, para que los tests sean rápidos."""
    monkeypatch.setattr(chain, "RETRY_WAIT", {"max": 0, "jitter": 0})


@pytest.fixture
def fake_chat_model(monkeypatch):
    """Fábrica de modelos reales de LangChain conectados a un proveedor simulado.

    ``fake_chat_model(provider, *responses)`` devuelve ``(model, requests)``.
    Cada respuesta es un diccionario con ``content`` y, opcionales, ``reason``
    (motivo de corte; ``None`` explícito lo omite), ``refusal`` (solo OpenAI),
    ``status`` (error HTTP, con ``message`` opcional) o ``raw`` (cuerpo HTTP 200
    literal, con ``type`` como content-type). Se entregan en orden, una por
    solicitud; la última se repite.
    """

    def factory(provider, *responses):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            response = responses[min(len(requests), len(responses)) - 1]
            if "status" in response:
                message = response.get("message", "error simulado")
                error = {"error": {"type": "x", "message": message}}
                return httpx2.Response(response["status"], json={"type": "error", **error})
            if "raw" in response:
                headers = {"content-type": response.get("type", "application/json")}
                return httpx2.Response(200, content=response["raw"], headers=headers)
            body = _structured_response(
                provider, response["content"], response.get("reason"), response.get("refusal")
            )
            if "reason" in response and response["reason"] is None:
                if provider == "openai":
                    body["choices"][0]["finish_reason"] = None
                else:
                    body["stop_reason"] = None
            return httpx2.Response(200, json=body)

        monkeypatch.setenv(f"{provider.upper()}_API_KEY", DUMMY_KEY)
        model = chain.create_chat_model(provider)
        options = {
            "http_client": httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
            "max_retries": 0,
        }
        if provider == "openai":
            model.root_async_client = model.root_async_client.with_options(**options)
            model.async_client = model.root_async_client.chat.completions
        else:
            # ``_async_client`` es una propiedad en caché: se reemplaza su valor.
            model.__dict__["_async_client"] = model._async_client.with_options(**options)
        return model, requests

    return factory
