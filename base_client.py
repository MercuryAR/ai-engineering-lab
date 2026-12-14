"""Clase base abstracta para los clientes LLM asíncronos.

Define el contrato común que deben cumplir todos los proveedores (OpenAI,
Anthropic, etc.): ``generate()`` devuelve la respuesta completa y ``stream()``
entrega los tokens a medida que llegan. También define la política común de
reintentos y tiempo de espera, y el formato de los mensajes de error
controlados, y lleva la cuenta de tokens usados por la conversación (con un
límite opcional). Este módulo no importa ningún SDK ni realiza llamadas de red.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig


class BaseLLMClient(ABC):
    """Interfaz asíncrona común para cualquier proveedor de LLM.

    Las subclases deben implementar ``generate()`` y ``stream()``. La
    configuración recibida en el constructor se usa por defecto, y cada
    llamada puede sobrescribirla con su propio ``ModelConfig``.

    Manejo de errores: los errores de la API (red, tiempo de espera, límite
    de tasa, cuota, API key inválida, etc.) no cortan el programa.
    ``generate()`` devuelve un mensaje controlado y ``stream()`` lo entrega
    como último fragmento. Ese mensaje empieza con ``ERROR_PREFIX``, así que
    quien lo recibe puede detectarlo con::

        if respuesta.startswith(BaseLLMClient.ERROR_PREFIX): ...

    En ``stream()``, si ya se había entregado texto, el fragmento de error
    empieza con un salto de línea (``"\n"``); se detecta con::

        if fragmento.lstrip().startswith(BaseLLMClient.ERROR_PREFIX): ...

    Los ``ValueError`` por mensajes inválidos sí se siguen lanzando: son
    errores de programación y no deben ocultarse.

    Conversación y límite de tokens: no hay un objeto "conversación"; se
    considera conversación toda la vida de una instancia del cliente. Cada
    respuesta correcta suma sus tokens de entrada y de salida a
    ``tokens_used``. Si se indicó ``max_conversation_tokens`` y ya se llegó a
    ese total, las llamadas siguientes no contactan al proveedor y devuelven
    el mensaje controlado de ``TOKEN_LIMIT_DETAIL``. ``reset_usage()`` pone
    la cuenta en cero para empezar otra conversación con el mismo cliente.
    """

    PROVIDER_NAME = "LLM"
    """Nombre del proveedor que aparece en los mensajes de error."""

    ERROR_PREFIX = "[Error]"
    """Prefijo con el que empiezan todos los mensajes de error controlados."""

    MAX_RETRIES = 3
    """Reintentos automáticos por defecto que hace el SDK ante errores transitorios.

    Se puede cambiar por cliente con el argumento ``max_retries`` del
    constructor (entre 0 y ``MAX_RETRIES_LIMIT``). La espera entre
    reintentos (backoff exponencial) la decide el SDK y no es configurable.

    El SDK del proveedor reintenta por su cuenta, con espera exponencial,
    los errores de conexión, los tiempos de espera agotados y las
    respuestas HTTP 408, 409, 429 y 5xx. No se agrega otro bucle de
    reintentos encima, y un stream nunca se reintenta una vez que empezó a
    entregar texto.
    """

    MAX_RETRIES_LIMIT = 10
    """Máximo de reintentos que se acepta en ``max_retries``."""

    MAX_TOTAL_WAIT = 120.0
    """Tope total de espera de una llamada, en segundos, incluidos los reintentos.

    Es fijo: no crece al configurar más reintentos o un ``timeout`` mayor, así
    que una llamada nunca espera más que esto aunque falten reintentos por
    hacer. Por eso ``timeout`` no puede superarlo.

    ``TIMEOUT`` limita cada operación de red, pero no las pausas entre
    reintentos: el SDK de Anthropic obedece el encabezado ``retry-after``
    sin límite. Este tope evita que el programa quede esperando
    indefinidamente. En ``stream()`` solo cubre la apertura del stream; una
    vez que empieza a llegar la respuesta, no se corta.
    """

    TOTAL_TIMEOUT_DETAIL = "tiempo de espera agotado tras varios reintentos."
    """Detalle del mensaje controlado cuando se supera ``MAX_TOTAL_WAIT``."""

    TIMEOUT = 60.0
    """Tiempo máximo de espera por defecto, en segundos, de cada operación de red.

    Se puede cambiar por cliente con el argumento ``timeout`` del
    constructor (mayor que 0 y no mayor que ``MAX_TOTAL_WAIT``).

    Se aplica por separado a conectar, enviar y esperar cada parte de la
    respuesta; no limita la duración total de un stream que sigue
    recibiendo texto.
    """

    MAX_DETAIL_LENGTH = 200
    """Largo máximo del texto del proveedor incluido en un mensaje de error."""

    TOKEN_LIMIT_DETAIL = (
        "límite de tokens de la conversación alcanzado (usados {used} de {limit}). "
        "Usa reset_usage() para empezar otra."
    )
    """Detalle del mensaje controlado cuando se alcanzó ``max_conversation_tokens``."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        max_retries: int | None = None,
        timeout: float | None = None,
        max_conversation_tokens: int | None = None,
    ) -> None:
        """Guarda la configuración por defecto y los límites del cliente.

        ``max_retries`` y ``timeout`` en ``None`` usan ``MAX_RETRIES`` y
        ``TIMEOUT``; las subclases los pasan al SDK. ``max_conversation_tokens``
        en ``None`` significa sin límite de tokens. Lanza ``ValueError`` si
        algún valor no es válido, antes de crear el SDK.
        """
        self.config = config.model_copy() if config is not None else ModelConfig()
        self.max_retries = self._validate_max_retries(max_retries)
        self.timeout = self._validate_timeout(timeout)
        self._max_conversation_tokens = self._validate_token_limit(max_conversation_tokens)
        self._tokens_used = 0

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        """Envía la conversación y devuelve el texto completo de la respuesta.

        Ante un error de la API devuelve un mensaje que empieza con
        ``ERROR_PREFIX`` en lugar de lanzar la excepción.
        """
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[str]:
        """Envía la conversación y entrega los tokens a medida que llegan.

        Las subclases lo implementan como generador asíncrono (con ``yield``)
        y se consume así::

            async for token in client.stream(messages):
                print(token, end="")

        Ante un error de la API entrega un último fragmento con el mensaje
        controlado (que empieza con ``ERROR_PREFIX``) y termina.

        El ``yield`` inalcanzable de abajo convierte también este método en
        un generador asíncrono, de modo que la firma declarada coincide con
        la de las subclases: llamar a ``stream()`` devuelve directamente un
        ``AsyncIterator[str]`` y no una corrutina que haya que esperar.
        """
        raise NotImplementedError
        yield  # Inalcanzable: solo marca el método como generador asíncrono.

    # --- Validación de límites ----------------------------------------------

    @classmethod
    def _validate_max_retries(cls, value: int | None) -> int:
        """Devuelve ``max_retries`` validado, o ``MAX_RETRIES`` si es ``None``.

        Debe ser un entero entre 0 y ``MAX_RETRIES_LIMIT`` (``bool`` no se
        acepta). Lanza ``ValueError`` si no lo es.
        """
        if value is None:
            return cls.MAX_RETRIES
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= cls.MAX_RETRIES_LIMIT
        ):
            raise ValueError(
                f"max_retries debe ser un entero entre 0 y {cls.MAX_RETRIES_LIMIT}; "
                f"se recibió {value!r:.80}"
            )
        return value

    @classmethod
    def _validate_timeout(cls, value: float | None) -> float:
        """Devuelve ``timeout`` validado (en segundos), o ``TIMEOUT`` si es ``None``.

        Debe ser un número finito mayor que 0 y no mayor que
        ``MAX_TOTAL_WAIT`` (``bool`` no se acepta). Lanza ``ValueError`` si no
        lo es.
        """
        if value is None:
            return cls.TIMEOUT
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value <= cls.MAX_TOTAL_WAIT
        ):
            raise ValueError(
                "timeout debe ser un número de segundos mayor que 0 y no mayor que "
                f"{cls.MAX_TOTAL_WAIT:g} (MAX_TOTAL_WAIT); se recibió {value!r:.80}"
            )
        return float(value)

    @staticmethod
    def _validate_token_limit(value: int | None) -> int | None:
        """Devuelve ``max_conversation_tokens`` validado (``None`` = sin límite).

        Debe ser un entero mayor que 0 (``bool`` no se acepta). Lanza
        ``ValueError`` si no lo es.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                "max_conversation_tokens debe ser un entero mayor que 0 o None (sin "
                f"límite); se recibió {value!r:.80}"
            )
        return value

    # --- Uso de tokens de la conversación -----------------------------------

    @property
    def tokens_used(self) -> int:
        """Tokens usados en la conversación actual (entrada + salida).

        Solo cuenta respuestas completas: una llamada que falla, un stream
        que se corta o que se deja de iterar antes de terminar no suma nada,
        aunque el proveedor pueda haber cobrado tokens. Si la respuesta no
        informa el uso, esa llamada suma 0.
        """
        return self._tokens_used

    @property
    def max_conversation_tokens(self) -> int | None:
        """Límite de tokens de la conversación, o ``None`` si no hay límite."""
        return self._max_conversation_tokens

    def reset_usage(self) -> None:
        """Pone en cero ``tokens_used`` para empezar una conversación nueva."""
        self._tokens_used = 0

    def _token_limit_error(self) -> str | None:
        """Devuelve el mensaje controlado si ya se alcanzó el límite, o ``None``.

        Se consulta antes de cada solicitud: si devuelve un mensaje, no se
        contacta al proveedor. El límite se revisa antes de llamar y no
        durante la respuesta, así que la última llamada permitida puede dejar
        ``tokens_used`` por encima del límite. Con llamadas concurrentes sobre
        el mismo cliente, varias pueden pasar la revisión antes de que alguna
        sume su uso.
        """
        limit = self._max_conversation_tokens
        if limit is None or self._tokens_used < limit:
            return None
        return self._error_message(
            self.TOKEN_LIMIT_DETAIL.format(used=self._tokens_used, limit=limit)
        )

    def _add_usage(self, *counts: object) -> None:
        """Suma a ``tokens_used`` los conteos de tokens de una respuesta.

        Ignora los valores que no son enteros no negativos (por ejemplo,
        ``None`` si el proveedor no informó el uso), así un uso ausente cuenta
        como 0 en lugar de provocar un error.
        """
        for count in counts:
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                self._tokens_used += count

    def _resolve_config(self, config: ModelConfig | None) -> ModelConfig:
        """Devuelve la configuración de la llamada o, si no hay, la del cliente."""
        return config if config is not None else self.config

    @staticmethod
    def _validate_messages(messages: list[ChatMessage]) -> None:
        """Comprueba que ``messages`` sea una lista no vacía de ``ChatMessage``.

        Lanza ``ValueError`` si no se cumple, antes de contactar al proveedor.
        """
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages debe ser una lista no vacía de ChatMessage")
        if not all(isinstance(message, ChatMessage) for message in messages):
            raise ValueError("todos los elementos de messages deben ser ChatMessage")

    # --- Manejo de errores -------------------------------------------------

    def _describe_error(self, exc: Exception) -> str | None:
        """Traduce una excepción del SDK a un detalle en español.

        Cada subclase la sobrescribe con las excepciones de su SDK. Devuelve
        ``None`` si la excepción no es un error conocido de la API; en ese
        caso se vuelve a lanzar, porque es un error inesperado.
        """
        return None

    def _error_message(self, detail: str) -> str:
        """Arma el mensaje controlado: ``"[Error] <Proveedor>: <detalle>"``."""
        return f"{self.ERROR_PREFIX} {self.PROVIDER_NAME}: {detail}"

    def _api_error_message(self, exc: Exception, after_text: bool = False) -> str:
        """Convierte un error de la API en el mensaje controlado.

        Si ``_describe_error()`` no reconoce la excepción, la vuelve a lanzar.
        Con ``after_text=True`` (un stream que ya entregó texto) antepone un
        salto de línea para que el error no quede pegado a la respuesta.
        """
        detail = self._describe_error(exc)
        if detail is None:
            raise exc
        message = self._error_message(detail)
        return f"\n{message}" if after_text else message

    @classmethod
    def _short_api_detail(cls, exc: Exception) -> str:
        """Devuelve un resumen breve y seguro del error informado por la API.

        Usa solo el campo ``message`` del cuerpo del error (nunca el cuerpo
        completo ni la solicitud), en una sola línea y recortado a
        ``MAX_DETAIL_LENGTH`` caracteres. Si no hay mensaje, informa el
        código HTTP cuando existe.
        """
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        if isinstance(message, str) and message.strip():
            # Una sola línea y sin caracteres de control (p. ej., escapes ANSI).
            text = "".join(ch for ch in " ".join(message.split()) if ch.isprintable())
            if len(text) > cls.MAX_DETAIL_LENGTH:
                text = text[: cls.MAX_DETAIL_LENGTH - 3] + "..."
            return text
        status_code = getattr(exc, "status_code", None)
        return f"código HTTP {status_code}" if status_code else "sin detalles"
