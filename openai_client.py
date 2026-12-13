"""Cliente LLM para OpenAI basado en el SDK oficial asíncrono (``AsyncOpenAI``).

Implementa el contrato de ``BaseLLMClient``: ``generate()`` envía la
conversación con ``await client.chat.completions.create(...)`` para no
bloquear el event loop. Importar este módulo no realiza llamadas de red ni
lee variables de entorno; la clave se resuelve al crear el cliente.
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
        self._validate_messages(messages)
        resolved = self._resolve_config(config)

        response = await self._client.chat.completions.create(
            model=resolved.model or self.DEFAULT_MODEL,
            messages=[message.model_dump() for message in messages],
            temperature=resolved.temperature,
            max_completion_tokens=resolved.max_tokens,
        )
        return response.choices[0].message.content or ""

    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Entregará los tokens a medida que lleguen (pendiente de implementar).

        Por ahora lanza ``NotImplementedError`` al iterarlo. El ``yield``
        inalcanzable mantiene el método como generador asíncrono, igual que
        en ``BaseLLMClient``.
        """
        raise NotImplementedError("El streaming se implementa en la tarea #7")
        yield  # Inalcanzable: solo marca el método como generador asíncrono.
