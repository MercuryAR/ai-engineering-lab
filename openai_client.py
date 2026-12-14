"""Cliente LLM para OpenAI basado en el SDK oficial asíncrono (``AsyncOpenAI``).

Implementa el contrato de ``BaseLLMClient``: ``generate()`` envía la
conversación con ``await client.chat.completions.create(...)`` y ``stream()``
recorre con ``async for`` el stream del SDK, entregando los fragmentos de
texto a medida que llegan, sin bloquear el event loop. Los errores de red,
de límite de tasa y demás errores de la API se convierten en un mensaje
controlado en lugar de cortar el programa. Importar este módulo no realiza
llamadas de red ni lee variables de entorno; la clave se resuelve al crear
el cliente.
"""

import asyncio
from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class OpenAIClient(BaseLLMClient):
    """Cliente asíncrono para la API de Chat Completions de OpenAI."""

    PROVIDER_NAME = "OpenAI"
    """Nombre del proveedor que aparece en los mensajes de error."""

    DEFAULT_MODEL = "gpt-5.4-mini"
    """Modelo usado cuando ``ModelConfig.model`` es ``None``."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        api_key: str | None = None,
        *,
        max_retries: int | None = None,
        timeout: float | None = None,
        max_conversation_tokens: int | None = None,
    ) -> None:
        """Crea el cliente con la configuración por defecto y el SDK asíncrono.

        Si ``api_key`` es ``None``, el SDK toma la clave de la variable de
        entorno ``OPENAI_API_KEY``. El SDK se configura con ``max_retries``
        reintentos automáticos y ``timeout`` segundos por intento (por
        defecto ``MAX_RETRIES`` y ``TIMEOUT``). ``max_conversation_tokens``
        es el límite opcional de tokens de la conversación (ver
        ``BaseLLMClient``). Lanza ``ValueError`` si algún valor no es válido o
        si no hay ninguna clave disponible. Este constructor no carga
        archivos ``.env`` ni registra la clave.
        """
        super().__init__(
            config,
            max_retries=max_retries,
            timeout=timeout,
            max_conversation_tokens=max_conversation_tokens,
        )
        try:
            self._client = AsyncOpenAI(
                api_key=api_key,
                max_retries=self.max_retries,
                timeout=self.timeout,
            )
        except openai.OpenAIError as exc:
            raise ValueError(
                "Falta la API key de OpenAI: define OPENAI_API_KEY en el .env"
            ) from exc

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

    def _describe_error(self, exc: Exception) -> str | None:
        """Traduce una excepción del SDK de OpenAI a un detalle en español.

        Las clases se revisan de la más específica a la más general (por
        ejemplo, ``APITimeoutError`` es subclase de ``APIConnectionError``).
        Nunca incluye la API key ni el cuerpo completo de la respuesta.
        Devuelve ``None`` para excepciones que no son errores de la API.
        """
        if isinstance(exc, openai.RateLimitError):
            if "insufficient_quota" in (exc.code, exc.type):
                return "cuota agotada. Revisa el plan y la facturación de tu cuenta."
            return (
                "límite de solicitudes alcanzado (rate limit). "
                "Espera unos segundos y vuelve a intentarlo."
            )
        if isinstance(exc, openai.AuthenticationError):
            return "API key inválida o revocada. Revisa OPENAI_API_KEY en el .env."
        if isinstance(exc, openai.PermissionDeniedError):
            return "acceso denegado: la API key no tiene permiso para este recurso."
        if isinstance(exc, openai.APITimeoutError):
            return "tiempo de espera agotado: el servicio no respondió a tiempo."
        if isinstance(exc, openai.APIConnectionError):
            return "error de red: no se pudo conectar con el servicio. Revisa tu conexión."
        if isinstance(exc, openai.InternalServerError):
            return "el servicio no está disponible en este momento. Inténtalo más tarde."
        if isinstance(exc, (openai.BadRequestError, openai.NotFoundError)):
            return f"solicitud inválida: {self._short_api_detail(exc)}"
        if isinstance(exc, openai.APIStatusError):
            return f"error de la API (HTTP {exc.status_code}): {self._short_api_detail(exc)}"
        if isinstance(exc, openai.APIError):
            return f"error de la API: {self._short_api_detail(exc)}"
        return None

    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        """Envía la conversación a OpenAI y devuelve el texto de la respuesta.

        Valida los mensajes antes de contactar al proveedor (lanza
        ``ValueError`` si no son válidos). Si el modelo no devuelve contenido
        de texto, retorna una cadena vacía.

        Si la API falla (red, tiempo de espera, rate limit, cuota, API key
        inválida, modelo inexistente, error del servidor...), devuelve un
        mensaje que empieza con ``"[Error] OpenAI:"`` en lugar de lanzar la
        excepción. Antes de eso, el SDK ya reintentó los errores transitorios
        hasta ``MAX_RETRIES`` veces. Si la llamada completa (con reintentos)
        supera ``MAX_TOTAL_WAIT`` segundos, también devuelve un mensaje
        controlado. El texto devuelto proviene del modelo y debe tratarse
        como no confiable por quien lo consuma.

        Si ya se alcanzó ``max_conversation_tokens``, devuelve el mensaje
        controlado de ``TOKEN_LIMIT_DETAIL`` sin contactar al proveedor. Una
        respuesta correcta suma ``usage.prompt_tokens`` y
        ``usage.completion_tokens`` a ``tokens_used``.
        """
        request = self._build_request(messages, config)
        if (limit_error := self._token_limit_error()) is not None:
            return limit_error
        try:
            async with asyncio.timeout(self.MAX_TOTAL_WAIT):
                response = await self._client.chat.completions.create(**request)
        except TimeoutError:
            return self._error_message(self.TOTAL_TIMEOUT_DETAIL)
        except openai.OpenAIError as exc:
            return self._api_error_message(exc)
        self._add_usage_from(getattr(response, "usage", None))
        return response.choices[0].message.content or ""

    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Envía la conversación a OpenAI y entrega el texto a medida que llega.

        Es un generador asíncrono: pide la respuesta con ``stream=True`` y
        recorre con ``async for`` los fragmentos (chunks) del SDK, haciendo
        ``yield`` del texto de cada uno. Se pide el uso de tokens con
        ``stream_options={"include_usage": True}``: llega en un fragmento
        final sin ``choices``, que no entrega texto pero se suma a
        ``tokens_used`` al terminar el stream. Se omiten los fragmentos que no
        traen texto. Usa los mismos parámetros que ``generate()``, así que
        unir todos los fragmentos da el mismo texto completo.

        Si la API falla, entrega un último fragmento con el mensaje
        controlado (``"[Error] OpenAI: ..."``) y termina sin lanzar la
        excepción. Si el error ocurre después de haber entregado texto (por
        ejemplo, se corta la conexión a mitad de la respuesta), el texto ya
        entregado se conserva y el mensaje empieza con un salto de línea. El
        SDK solo reintenta la solicitud inicial; un stream que ya empezó no
        se reintenta. Abrir el stream (con reintentos) tiene un tope de
        ``MAX_TOTAL_WAIT`` segundos; una vez abierto, el tope se quita para
        no cortar respuestas largas.

        La validación de los mensajes ocurre al empezar a iterar (lanza
        ``ValueError`` antes de contactar al proveedor). Si quien consume deja
        de iterar antes de tiempo, al cerrarse el generador se cierra también
        la respuesta HTTP del SDK. Los fragmentos provienen del modelo y deben
        tratarse como no confiables.

        Si ya se alcanzó ``max_conversation_tokens``, entrega solo el mensaje
        controlado de ``TOKEN_LIMIT_DETAIL`` sin contactar al proveedor. El
        uso se suma solo si el stream termina sin error.
        """
        request = self._build_request(messages, config)
        if (limit_error := self._token_limit_error()) is not None:
            yield limit_error
            return
        sent_text = False
        usage = None
        try:
            async with asyncio.timeout(self.MAX_TOTAL_WAIT) as deadline:
                response_stream = await self._client.chat.completions.create(
                    **request, stream=True, stream_options={"include_usage": True}
                )
                deadline.reschedule(None)  # Stream abierto: sin tope total.
                async with response_stream:
                    async for chunk in response_stream:
                        if getattr(chunk, "usage", None) is not None:
                            usage = chunk.usage
                        if not chunk.choices:
                            continue
                        text = chunk.choices[0].delta.content
                        if text:
                            sent_text = True
                            yield text
        except TimeoutError:
            message = self._error_message(self.TOTAL_TIMEOUT_DETAIL)
            yield f"\n{message}" if sent_text else message
        except openai.OpenAIError as exc:
            yield self._api_error_message(exc, after_text=sent_text)
            return
        self._add_usage_from(usage)

    def _add_usage_from(self, usage: object) -> None:
        """Suma a ``tokens_used`` el uso informado por OpenAI (``CompletionUsage``).

        Si ``usage`` es ``None`` o le faltan campos, esa respuesta suma 0.
        """
        self._add_usage(
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )
