"""Cliente LLM para Anthropic basado en el SDK oficial asíncrono (``AsyncAnthropic``).

Implementa el contrato de ``BaseLLMClient``: ``generate()`` envía la
conversación con ``await client.messages.create(...)`` y ``stream()`` recorre
con ``async for`` el stream del SDK (``client.messages.stream(...)``),
entregando los fragmentos de texto a medida que llegan, sin bloquear el event
loop. Importar este módulo no realiza llamadas de red ni lee variables de
entorno; la clave se resuelve al crear el cliente.
"""

from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class AnthropicClient(BaseLLMClient):
    """Cliente asíncrono para la API de Messages de Anthropic (modelos Claude).

    Diferencias con otros proveedores que conviene conocer:

    - ``ModelConfig.temperature`` se ignora: los modelos actuales de Claude
      rechazan valores no predeterminados de ``temperature`` (HTTP 400), y con
      la versión de API que usa el SDK instalado (``2026-10-21``) enviarlo
      devuelve error en todos los modelos. Por eso este cliente nunca lo envía.
    - Los mensajes con rol ``system`` no van en la lista ``messages``: la API
      los recibe en el parámetro ``system``.
    - ``max_tokens`` es obligatorio en esta API y se toma de
      ``ModelConfig.max_tokens``.
    - Siempre se envía ``output_config={"effort": EFFORT}`` (ver ``EFFORT``).
      Si se elige un modelo que no admite ``effort``, la API puede rechazar
      la solicitud.
    """

    DEFAULT_MODEL = "claude-opus-5-5"
    """Modelo usado cuando ``ModelConfig.model`` es ``None``."""

    EFFORT = "low"
    """Nivel de esfuerzo enviado en ``output_config``.

    En Claude Opus 5.5 el razonamiento (thinking) está siempre activo y sus
    tokens cuentan dentro de ``max_tokens``. Con el valor por defecto de
    1024 tokens, un esfuerzo bajo evita que el razonamiento consuma el
    presupuesto y la respuesta visible quede truncada.
    """

    def __init__(
        self,
        config: ModelConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        """Crea el cliente con la configuración por defecto y el SDK asíncrono.

        Si ``api_key`` es ``None``, el SDK resuelve las credenciales desde el
        entorno (por ejemplo, la variable ``ANTHROPIC_API_KEY``). Si no
        encuentra ninguna, el cliente se crea igual y el SDK lanza el error
        en la primera solicitud. Este
        constructor no carga archivos ``.env`` ni registra la clave.
        """
        super().__init__(config)
        self._client = AsyncAnthropic(api_key=api_key)

    def _build_request(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None,
    ) -> dict:
        """Valida los mensajes y arma los parámetros comunes de la solicitud.

        Lo usan ``generate()`` y ``stream()`` para enviar exactamente los
        mismos parámetros. Los mensajes ``system`` se unen con una línea en
        blanco y van en el parámetro ``system``; el resto se envía en orden.
        ``ModelConfig.temperature`` no se envía (ver la documentación de la
        clase). Lanza ``ValueError`` si los mensajes no son válidos o si todos
        son ``system``, antes de contactar al proveedor.
        """
        self._validate_messages(messages)
        resolved = self._resolve_config(config)

        system_parts = [m.content for m in messages if m.role == "system"]
        chat_messages = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        if not chat_messages:
            raise ValueError("Debe haber al menos un mensaje que no sea system")

        request: dict = {
            "model": resolved.model or self.DEFAULT_MODEL,
            "max_tokens": resolved.max_tokens,
            "messages": chat_messages,
            "output_config": {"effort": self.EFFORT},
        }
        if system_parts:
            request["system"] = "\n\n".join(system_parts)
        return request

    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        """Envía la conversación a Claude y devuelve el texto de la respuesta.

        Valida los mensajes antes de contactar al proveedor (lanza
        ``ValueError`` si no son válidos o si todos son ``system``). Los
        mensajes ``system`` se unen con una línea en blanco y se envían en el
        parámetro ``system``; el resto se envía en orden. Si tras quitarlos el
        primer mensaje es ``assistant``, se envía tal cual y la API decidirá.

        ``ModelConfig.temperature`` no se envía (ver la documentación de la
        clase). La respuesta puede incluir bloques de razonamiento; solo se
        concatenan los bloques de tipo ``text``. Si no hay texto (por ejemplo,
        cuando el modelo rechaza responder), retorna una cadena vacía. El texto
        devuelto proviene del modelo y debe tratarse como no confiable por
        quien lo consuma.
        """
        request = self._build_request(messages, config)
        response = await self._client.messages.create(**request)
        return "".join(
            block.text for block in response.content if block.type == "text"
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Envía la conversación a Claude y entrega el texto a medida que llega.

        Es un generador asíncrono: abre el stream del SDK con
        ``async with client.messages.stream(...)`` y recorre con
        ``async for`` su ``text_stream``, haciendo ``yield`` de cada fragmento
        de texto. ``text_stream`` solo entrega los deltas de tipo
        ``text_delta``, así que el razonamiento (thinking) nunca se entrega.
        Usa los mismos parámetros que ``generate()`` (mensajes ``system`` en
        ``system``, sin ``temperature``, mismo ``output_config``), así que unir
        todos los fragmentos da el mismo texto completo.

        La validación de los mensajes ocurre al empezar a iterar (lanza
        ``ValueError`` antes de contactar al proveedor). Si quien consume deja
        de iterar antes de tiempo, al cerrarse el generador el ``async with``
        cierra el stream y la respuesta HTTP del SDK. Los fragmentos provienen
        del modelo y deben tratarse como no confiables.
        """
        request = self._build_request(messages, config)
        async with self._client.messages.stream(**request) as response_stream:
            async for text in response_stream.text_stream:
                yield text
