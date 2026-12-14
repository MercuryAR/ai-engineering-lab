"""Cliente LLM para Anthropic basado en el SDK oficial asíncrono (``AsyncAnthropic``).

Implementa el contrato de ``BaseLLMClient``: ``generate()`` envía la
conversación con ``await client.messages.create(...)`` y ``stream()`` recorre
con ``async for`` el stream del SDK (``client.messages.stream(...)``),
entregando los fragmentos de texto a medida que llegan, sin bloquear el event
loop. Los errores de red, de límite de tasa y demás errores de la API se
convierten en un mensaje controlado en lugar de cortar el programa. Importar
este módulo no realiza llamadas de red ni lee variables de entorno; la clave
se resuelve al crear el cliente.
"""

import asyncio
import warnings
from collections.abc import AsyncIterator

import anthropic
from anthropic import AsyncAnthropic

from base_client import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class AnthropicClient(BaseLLMClient):
    """Cliente asíncrono para la API de Messages de Anthropic (modelos Claude).

    Diferencias con otros proveedores que conviene conocer:

    - ``ModelConfig.temperature`` se ignora: los modelos actuales de Claude
      rechazan valores no predeterminados de ``temperature`` (HTTP 400), y con
      la versión de API que usa el SDK instalado (``2026-10-21``) enviarlo
      devuelve error en todos los modelos. Por eso este cliente nunca lo envía,
      para ningún modelo: no se decide por modelo ni por versión de API.
      Para que el descarte no pase en silencio, si la configuración resuelta
      trae una ``temperature`` distinta del valor por defecto de
      ``ModelConfig`` se emite un ``UserWarning`` (ver
      ``TEMPERATURE_WARNING``). Es solo un aviso: la solicitud se envía igual.
    - Los mensajes con rol ``system`` no van en la lista ``messages``: la API
      los recibe en el parámetro ``system``.
    - ``max_tokens`` es obligatorio en esta API y se toma de
      ``ModelConfig.max_tokens``.
    - Siempre se envía ``output_config={"effort": EFFORT}`` (ver ``EFFORT``).
      Si se elige un modelo que no admite ``effort``, la API puede rechazar
      la solicitud.
    - Si el modelo se niega a responder (``stop_reason == "refusal"``) se
      devuelve un mensaje controlado (ver ``REFUSAL_DETAIL``). Si la
      respuesta se corta por ``max_tokens``, se devuelve el texto parcial
      sin aviso adicional.
    """

    PROVIDER_NAME = "Anthropic"
    """Nombre del proveedor que aparece en los mensajes de error."""

    REFUSAL_DETAIL = "El modelo rechazó responder esta solicitud."
    """Detalle del mensaje controlado cuando ``stop_reason`` es ``"refusal"``."""

    QUOTA_ERRORS = (
        anthropic.PaymentRequiredError,
        anthropic.EnforcedSpendLimitReachedError,
        anthropic.ContractSpendLimitReachedError,
    )
    """Errores del SDK que indican falta de saldo o límite de gasto alcanzado."""

    TEMPERATURE_WARNING = (
        "Anthropic ignora ModelConfig.temperature={temperature}: no se envía a la "
        "API porque la versión que usa el SDK instalado (2026-10-21) rechaza "
        "valores no predeterminados (HTTP 400). La respuesta se genera con el "
        "valor por defecto del modelo."
    )
    """Aviso (``UserWarning``) cuando se pide una ``temperature`` no predeterminada.

    Se puede silenciar con el módulo ``warnings``, por ejemplo
    ``warnings.filterwarnings("ignore", message="Anthropic ignora", category=UserWarning)``.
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
        *,
        max_retries: int | None = None,
        timeout: float | None = None,
        max_conversation_tokens: int | None = None,
    ) -> None:
        """Crea el cliente con la configuración por defecto y el SDK asíncrono.

        Si ``api_key`` es ``None``, el SDK resuelve las credenciales desde el
        entorno (por ejemplo, la variable ``ANTHROPIC_API_KEY``). El SDK se
        configura con ``max_retries`` reintentos automáticos y ``timeout``
        segundos por intento (por defecto ``MAX_RETRIES`` y ``TIMEOUT``).
        ``max_conversation_tokens`` es el límite opcional de tokens de la
        conversación (ver ``BaseLLMClient``). Este constructor no carga
        archivos ``.env`` ni registra la clave.

        Lanza ``ValueError`` si algún valor no es válido o si no hay ninguna
        credencial disponible. El SDK
        no falla al crearse sin clave (recién lanzaría ``TypeError`` en la
        primera solicitud), así que se comprueba aquí que haya resuelto
        alguna: ``api_key``, ``auth_token`` o un proveedor de ``credentials``.
        """
        super().__init__(
            config,
            max_retries=max_retries,
            timeout=timeout,
            max_conversation_tokens=max_conversation_tokens,
        )
        self._client = AsyncAnthropic(
            api_key=api_key,
            max_retries=self.max_retries,
            timeout=self.timeout,
        )
        if not (
            self._client.api_key
            or self._client.auth_token
            or self._client.credentials is not None
        ):
            raise ValueError(
                "Falta la API key de Anthropic: define ANTHROPIC_API_KEY en el .env"
            )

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
        clase); si difiere del valor por defecto de ``ModelConfig`` se emite un
        ``UserWarning`` con ``stacklevel=3``, para que apunte a la línea de
        quien llamó a ``generate()`` o itera ``stream()``, no a este módulo.
        Lanza ``ValueError`` si los mensajes no son válidos o si todos son
        ``system``, antes de contactar al proveedor (y antes de avisar).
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

        default_temperature = ModelConfig.model_fields["temperature"].default
        if resolved.temperature != default_temperature:
            # stacklevel=3: _build_request -> generate()/stream() -> quien llama.
            warnings.warn(
                self.TEMPERATURE_WARNING.format(temperature=resolved.temperature),
                UserWarning,
                stacklevel=3,
            )
        return request

    def _describe_error(self, exc: Exception) -> str | None:
        """Traduce una excepción del SDK de Anthropic a un detalle en español.

        Las clases se revisan de la más específica a la más general (por
        ejemplo, ``OverloadedError`` es subclase de ``InternalServerError`` y
        ``APITimeoutError`` de ``APIConnectionError``). Un error enviado a
        mitad de un stream llega como ``APIStatusError`` con el código HTTP
        del stream (200), así que solo se informa el código cuando es un
        error HTTP real (400 o más); si no, cae en el caso genérico. Nunca
        incluye la API key ni el cuerpo completo de la
        respuesta. Devuelve ``None`` para excepciones que no son errores
        conocidos de la API.
        """
        if isinstance(exc, self.QUOTA_ERRORS):
            return "cuota agotada o límite de gasto alcanzado. Revisa la facturación de tu cuenta."
        if isinstance(exc, anthropic.RateLimitError):
            return (
                "límite de solicitudes alcanzado (rate limit). "
                "Espera unos segundos y vuelve a intentarlo."
            )
        if isinstance(exc, anthropic.AuthenticationError):
            return "API key inválida o revocada. Revisa ANTHROPIC_API_KEY en el .env."
        if isinstance(exc, anthropic.PermissionDeniedError):
            return "acceso denegado: la API key no tiene permiso para este recurso."
        if isinstance(exc, anthropic.APITimeoutError):
            return "tiempo de espera agotado: el servicio no respondió a tiempo."
        if isinstance(exc, anthropic.APIConnectionError):
            return "error de red: no se pudo conectar con el servicio. Revisa tu conexión."
        if isinstance(exc, anthropic.OverloadedError):
            return "el servicio está sobrecargado en este momento. Inténtalo más tarde."
        if isinstance(exc, anthropic.InternalServerError):
            return "el servicio no está disponible en este momento. Inténtalo más tarde."
        if isinstance(exc, (anthropic.BadRequestError, anthropic.NotFoundError)):
            return f"solicitud inválida: {self._short_api_detail(exc)}"
        if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 400:
            return f"error de la API (HTTP {exc.status_code}): {self._short_api_detail(exc)}"
        if isinstance(exc, anthropic.APIError):
            return f"error de la API: {self._short_api_detail(exc)}"
        return None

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
        clase); si no es el valor por defecto, se emite un ``UserWarning`` al
        llamar. La respuesta puede incluir bloques de razonamiento; solo se
        concatenan los bloques de tipo ``text``. Si no hay texto, retorna una
        cadena vacía. Si el modelo rechaza responder, retorna solo el mensaje
        controlado de ``REFUSAL_DETAIL`` (se descarta el texto parcial).

        Si la API falla (red, tiempo de espera, rate limit, cuota, API key
        inválida, modelo inexistente, sobrecarga...), devuelve un mensaje que
        empieza con ``"[Error] Anthropic:"`` en lugar de lanzar la excepción.
        Antes de eso, el SDK ya reintentó los errores transitorios hasta
        ``MAX_RETRIES`` veces. Si la llamada completa (con reintentos) supera
        ``MAX_TOTAL_WAIT`` segundos, también devuelve un mensaje controlado.
        El texto devuelto proviene del modelo y debe tratarse como no
        confiable por quien lo consuma.

        Si ya se alcanzó ``max_conversation_tokens``, devuelve el mensaje
        controlado de ``TOKEN_LIMIT_DETAIL`` sin contactar al proveedor. Una
        respuesta correcta (incluida una negativa del modelo) suma
        ``usage.input_tokens`` y ``usage.output_tokens`` a ``tokens_used``.
        """
        request = self._build_request(messages, config)
        if (limit_error := self._token_limit_error()) is not None:
            return limit_error
        try:
            async with asyncio.timeout(self.MAX_TOTAL_WAIT):
                response = await self._client.messages.create(**request)
        except TimeoutError:
            return self._error_message(self.TOTAL_TIMEOUT_DETAIL)
        except anthropic.AnthropicError as exc:
            return self._api_error_message(exc)
        self._add_usage_from(response)
        if response.stop_reason == "refusal":
            return self._error_message(self.REFUSAL_DETAIL)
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

        Si la API falla, entrega un último fragmento con el mensaje
        controlado (``"[Error] Anthropic: ..."``) y termina sin lanzar la
        excepción. Si el error ocurre después de haber entregado texto (por
        ejemplo, se corta la conexión o llega un evento de error a mitad de
        la respuesta), el texto ya entregado se conserva y el mensaje empieza
        con un salto de línea. El SDK solo reintenta la solicitud inicial; un
        stream que ya empezó no se reintenta. Abrir el stream (con
        reintentos) tiene un tope de ``MAX_TOTAL_WAIT`` segundos; una vez
        abierto, el tope se quita para no cortar respuestas largas. Al
        terminar se revisa el mensaje final: si el modelo rechazó responder,
        se entrega también el mensaje controlado de ``REFUSAL_DETAIL``.

        La validación de los mensajes ocurre al empezar a iterar (lanza
        ``ValueError`` antes de contactar al proveedor). Por ser un generador
        asíncrono, el ``UserWarning`` por ``temperature`` no predeterminada
        tampoco se emite al llamar a ``stream()``, sino al pedir el primer
        fragmento (primer ``async for``/``__anext__``), y apunta a esa línea. Si quien consume deja
        de iterar antes de tiempo, al cerrarse el generador el ``async with``
        cierra el stream y la respuesta HTTP del SDK. Los fragmentos provienen
        del modelo y deben tratarse como no confiables.

        Si ya se alcanzó ``max_conversation_tokens``, entrega solo el mensaje
        controlado de ``TOKEN_LIMIT_DETAIL`` sin contactar al proveedor. El
        uso del mensaje final (``final_message.usage``) se suma solo si el
        stream termina sin error.
        """
        request = self._build_request(messages, config)
        if (limit_error := self._token_limit_error()) is not None:
            yield limit_error
            return
        sent_text = False
        try:
            async with asyncio.timeout(self.MAX_TOTAL_WAIT) as deadline:
                async with self._client.messages.stream(**request) as response_stream:
                    deadline.reschedule(None)  # Stream abierto: sin tope total.
                    async for text in response_stream.text_stream:
                        sent_text = True
                        yield text
                    final_message = await response_stream.get_final_message()
        except TimeoutError:
            message = self._error_message(self.TOTAL_TIMEOUT_DETAIL)
            yield f"\n{message}" if sent_text else message
            return
        except anthropic.AnthropicError as exc:
            yield self._api_error_message(exc, after_text=sent_text)
            return
        self._add_usage_from(final_message)
        if final_message.stop_reason == "refusal":
            refusal = self._error_message(self.REFUSAL_DETAIL)
            yield f"\n{refusal}" if sent_text else refusal

    def _add_usage_from(self, message: object) -> None:
        """Suma a ``tokens_used`` el uso de un ``Message`` de Anthropic.

        Cuenta ``input_tokens`` y ``output_tokens``. Si el mensaje no trae
        ``usage`` o le faltan esos campos, esa respuesta suma 0.
        """
        usage = getattr(message, "usage", None)
        self._add_usage(
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
        )
