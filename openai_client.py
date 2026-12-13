"""Cliente LLM para OpenAI basado en el SDK oficial asíncrono (``AsyncOpenAI``).

Implementa el contrato de ``BaseLLMClient``: ``generate()`` envía la
conversación con ``await client.chat.completions.create(...)`` y ``stream()``
recorre con ``async for`` el stream del SDK, entregando los fragmentos de
texto a medida que llegan, sin bloquear el event loop. Importar este módulo
no realiza llamadas de red ni lee variables de entorno; la clave se resuelve
al crear el cliente.
"""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class OpenAIClient(BaseLLMClient):
    """Cliente asíncrono para la API de Chat Completions de OpenAI."""

    DEFAULT_MODEL = "gpt-5.4-mini"
    """Modelo usado cuando ``ModelConfig.model`` es ``None``."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        """Crea el cliente con la configuración por defecto y el SDK asíncrono.

        Si ``api_key`` es ``None``, el SDK toma la clave de la variable de
        entorno ``OPENAI_API_KEY``. Este constructor no carga archivos ``.env``
        ni registra la clave.
        """
        super().__init__(config)
        self._client = AsyncOpenAI(api_key=api_key)

    def _build_request(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None,
    ) -> dict:
        """Valida los mensajes y arma los parámetros comunes de la solicitud.

        Lo usan ``generate()`` y ``stream()`` para enviar exactamente los
        mismos parámetros. Lanza ``ValueError`` si los mensajes no son
        válidos, antes de contactar al proveedor.
        """
        self._validate_messages(messages)
        resolved = self._resolve_config(config)
        return {
            "model": resolved.model or self.DEFAULT_MODEL,
            "messages": [message.model_dump() for message in messages],
            "temperature": resolved.temperature,
            "max_completion_tokens": resolved.max_tokens,
        }

    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        """Envía la conversación a OpenAI y devuelve el texto de la respuesta.

        Valida los mensajes antes de contactar al proveedor (lanza
        ``ValueError`` si no son válidos). Si el modelo no devuelve contenido
        de texto, retorna una cadena vacía. El texto devuelto proviene del
        modelo y debe tratarse como no confiable por quien lo consuma.
        """
        request = self._build_request(messages, config)
        response = await self._client.chat.completions.create(**request)
        return response.choices[0].message.content or ""

    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Envía la conversación a OpenAI y entrega el texto a medida que llega.

        Es un generador asíncrono: pide la respuesta con ``stream=True`` y
        recorre con ``async for`` los fragmentos (chunks) del SDK, haciendo
        ``yield`` del texto de cada uno. Se omiten los fragmentos sin
        ``choices`` (por ejemplo, uno final con el uso de tokens) y los que no
        traen texto. Usa los mismos parámetros que ``generate()``, así que
        unir todos los fragmentos da el mismo texto completo.

        La validación de los mensajes ocurre al empezar a iterar (lanza
        ``ValueError`` antes de contactar al proveedor). Si quien consume deja
        de iterar antes de tiempo, al cerrarse el generador se cierra también
        la respuesta HTTP del SDK. Los fragmentos provienen del modelo y deben
        tratarse como no confiables.
        """
        request = self._build_request(messages, config)
        response_stream = await self._client.chat.completions.create(
            **request, stream=True
        )
        async with response_stream:
            async for chunk in response_stream:
                if not chunk.choices:
                    continue
                text = chunk.choices[0].delta.content
                if text:
                    yield text
