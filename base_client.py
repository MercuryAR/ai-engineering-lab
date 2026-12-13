"""Clase base abstracta para los clientes LLM asíncronos.

Define el contrato común que deben cumplir todos los proveedores (OpenAI,
Anthropic, etc.): ``generate()`` devuelve la respuesta completa y ``stream()``
entrega los tokens a medida que llegan. También define la política común de
reintentos y tiempo de espera, y el formato de los mensajes de error
controlados. Este módulo no importa ningún SDK ni realiza llamadas de red.
"""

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
    """

    PROVIDER_NAME = "LLM"
    """Nombre del proveedor que aparece en los mensajes de error."""

    ERROR_PREFIX = "[Error]"
    """Prefijo con el que empiezan todos los mensajes de error controlados."""

    MAX_RETRIES = 3
    """Reintentos automáticos que hace el SDK ante errores transitorios.

    El SDK del proveedor reintenta por su cuenta, con espera exponencial,
    los errores de conexión, los tiempos de espera agotados y las
    respuestas HTTP 408, 409, 429 y 5xx. No se agrega otro bucle de
    reintentos encima, y un stream nunca se reintenta una vez que empezó a
    entregar texto.
    """

    MAX_TOTAL_WAIT = 120.0
    """Tope total de espera de una llamada, en segundos, incluidos los reintentos.

    ``TIMEOUT`` limita cada operación de red, pero no las pausas entre
    reintentos: el SDK de Anthropic obedece el encabezado ``retry-after``
    sin límite. Este tope evita que el programa quede esperando
    indefinidamente. En ``stream()`` solo cubre la apertura del stream; una
    vez que empieza a llegar la respuesta, no se corta.
    """

    TOTAL_TIMEOUT_DETAIL = "tiempo de espera agotado tras varios reintentos."
    """Detalle del mensaje controlado cuando se supera ``MAX_TOTAL_WAIT``."""

    TIMEOUT = 60.0
    """Tiempo máximo de espera, en segundos, de cada operación de red.

    Se aplica por separado a conectar, enviar y esperar cada parte de la
    respuesta; no limita la duración total de un stream que sigue
    recibiendo texto.
    """

    MAX_DETAIL_LENGTH = 200
    """Largo máximo del texto del proveedor incluido en un mensaje de error."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        """Guarda una copia de la configuración por defecto del cliente."""
        self.config = config.model_copy() if config is not None else ModelConfig()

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
