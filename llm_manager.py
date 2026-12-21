"""Gestor de proveedores LLM: elige el cliente según la configuración.

``AsyncLLMManager`` es la versión ampliada de un ``LLMFactory``: a partir del
nombre del proveedor (``openai`` o ``anthropic``), indicado como argumento o
en la variable ``LLM_PROVIDER`` del archivo ``.env``, devuelve el cliente
asíncrono que corresponde. También lee las variables opcionales de
reintentos, tiempo de espera y límite de tokens (``LLM_MAX_RETRIES``,
``LLM_TIMEOUT`` y ``LLM_MAX_CONVERSATION_TOKENS``). Importar este módulo no lee
el ``.env``, no crea clientes ni realiza llamadas de red.
"""

import os
import reprlib
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv

from anthropic_client import AnthropicClient
from base_client import BaseLLMClient
from openai_client import OpenAIClient
from schemas import ModelConfig

_REPR = reprlib.Repr(maxstring=80, maxother=80)
"""Acorta el valor recibido en los mensajes de error (evita textos enormes)."""


class UnsupportedProviderError(ValueError):
    """El proveedor de LLM falta o no está admitido por ``AsyncLLMManager``.

    Hereda de ``ValueError`` para que el código que ya captura ``ValueError``
    (por ejemplo ``modulo1.py``) siga funcionando sin cambios. Se usa tanto para
    un proveedor ausente o vacío como para uno desconocido; solo cambia el
    mensaje.

    Atributos:
        provider: valor recibido, sin normalizar (puede ser ``None``).
        supported: nombres admitidos, ordenados alfabéticamente.
    """

    def __init__(self, provider: object, supported: tuple[str, ...]) -> None:
        self.provider = provider
        self.supported = supported
        valid = ", ".join(supported)
        if provider is None or (isinstance(provider, str) and not provider.strip()):
            message = (
                "No se indicó el proveedor de LLM. Define la variable "
                f"LLM_PROVIDER en el archivo .env con uno de: {valid}"
            )
        else:
            message = (
                f"Proveedor de LLM no válido: {_REPR.repr(provider)}. "
                f"Las opciones válidas son: {valid}"
            )
        super().__init__(message)


class AsyncLLMManager:
    """Crea y conserva el cliente LLM del proveedor configurado.

    Uso típico::

        manager = AsyncLLMManager()      # lee LLM_PROVIDER del .env
        client = manager.get_client()
        respuesta = await client.generate(messages)

    El gestor no lee ni guarda claves de API: cada SDK las toma del entorno
    (``OPENAI_API_KEY`` o ``ANTHROPIC_API_KEY``), que ``load_dotenv()``
    completa con los valores del ``.env``.

    Reintentos, tiempo de espera y límite de tokens se toman de los
    argumentos del constructor o, si se omiten, de ``LLM_MAX_RETRIES``,
    ``LLM_TIMEOUT`` y ``LLM_MAX_CONVERSATION_TOKENS``. Una variable sin
    definir o vacía usa el valor por defecto del cliente (o sin límite de
    tokens).
    """

    ENV_MAX_RETRIES = "LLM_MAX_RETRIES"
    """Variable con los reintentos automáticos del SDK (entero de 0 a 10)."""

    ENV_TIMEOUT = "LLM_TIMEOUT"
    """Variable con el tiempo de espera por operación de red, en segundos."""

    ENV_MAX_CONVERSATION_TOKENS = "LLM_MAX_CONVERSATION_TOKENS"
    """Variable con el límite de tokens por conversación (entero mayor que 0)."""

    PROVIDERS: dict[str, type[BaseLLMClient]] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }
    """Proveedores admitidos: nombre en minúsculas -> clase del cliente."""

    def __init__(
        self,
        provider: str | None = None,
        config: ModelConfig | None = None,
        *,
        max_retries: int | None = None,
        timeout: float | None = None,
        max_conversation_tokens: int | None = None,
    ) -> None:
        """Valida el proveedor y guarda la configuración para el cliente.

        Siempre carga el ``.env`` con ``load_dotenv()`` (sin sobrescribir
        variables ya definidas en el entorno), así las claves de API quedan
        disponibles para el SDK. Si ``provider`` es ``None`` usa
        ``LLM_PROVIDER``; un ``provider`` explícito tiene prioridad. Lanza
        ``UnsupportedProviderError`` (subclase de ``ValueError``) si el
        proveedor falta o no es válido.

        Del mismo modo, ``max_retries``, ``timeout`` y
        ``max_conversation_tokens`` explícitos tienen prioridad sobre
        ``LLM_MAX_RETRIES``, ``LLM_TIMEOUT`` y ``LLM_MAX_CONVERSATION_TOKENS``.
        Todos se validan aquí, con los mismos rangos que el cliente: un valor
        inválido en una variable lanza ``ValueError`` con el nombre de la
        variable y el valor recibido; un argumento inválido, el ``ValueError``
        del cliente.
        """
        load_dotenv()
        if provider is None:
            provider = os.getenv("LLM_PROVIDER")
        self.provider = self._validate_provider(provider)

        # Los argumentos explícitos se validan ya, para fallar antes de get_client().
        if max_retries is None:
            max_retries = self._from_env(
                self.ENV_MAX_RETRIES,
                int,
                BaseLLMClient._validate_max_retries,
                f"Debe ser un número entero entre 0 y {BaseLLMClient.MAX_RETRIES_LIMIT}",
            )
        else:
            BaseLLMClient._validate_max_retries(max_retries)
        if timeout is None:
            timeout = self._from_env(
                self.ENV_TIMEOUT,
                float,
                BaseLLMClient._validate_timeout,
                "Debe ser un número de segundos mayor que 0 y no mayor que "
                f"{BaseLLMClient.MAX_TOTAL_WAIT:g}",
            )
        else:
            BaseLLMClient._validate_timeout(timeout)
        if max_conversation_tokens is None:
            max_conversation_tokens = self._from_env(
                self.ENV_MAX_CONVERSATION_TOKENS,
                int,
                BaseLLMClient._validate_token_limit,
                "Debe ser un número entero mayor que 0",
            )
        else:
            BaseLLMClient._validate_token_limit(max_conversation_tokens)

        self.config = config
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_conversation_tokens = max_conversation_tokens
        self._client: BaseLLMClient | None = None
        self._client_provider: str | None = None

    @classmethod
    def _validate_provider(cls, provider: object) -> str:
        """Normaliza el proveedor (``strip().lower()``) y comprueba que exista.

        Devuelve el nombre normalizado. Lanza ``UnsupportedProviderError`` si
        el valor es ``None``, no es texto, queda vacío al normalizarlo o no
        está en ``PROVIDERS``.
        """
        supported = tuple(sorted(cls.PROVIDERS))
        if not isinstance(provider, str):
            raise UnsupportedProviderError(provider, supported)
        normalized = provider.strip().lower()
        if normalized not in cls.PROVIDERS:
            raise UnsupportedProviderError(provider, supported)
        return normalized

    @staticmethod
    def _from_env(
        name: str,
        parse: Callable[[str], Any],
        validate: Callable[[Any], Any],
        requirement: str,
    ) -> Any:
        """Lee, convierte y valida la variable ``name``.

        Devuelve ``None`` si la variable no está definida o está vacía (solo
        espacios). Si no, convierte el texto con ``parse`` y lo valida con
        ``validate`` (los mismos validadores que usa el cliente). Ante
        cualquier valor inválido lanza ``ValueError`` con el nombre de la
        variable, el valor recibido (acortado) y ``requirement``.
        """
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return None
        try:
            return validate(parse(raw.strip()))
        except ValueError:
            raise ValueError(
                f"Valor inválido en la variable {name}: {_REPR.repr(raw)}. "
                f"{requirement} (o quedar vacía para usar el valor por defecto)."
            ) from None

    def get_client(self) -> BaseLLMClient:
        """Devuelve el cliente del proveedor, creándolo solo la primera vez.

        Antes de usarlo vuelve a validar ``self.provider``, por si se cambió
        después de crear el gestor: un valor inválido lanza
        ``UnsupportedProviderError`` y se acepta cualquier valor válido sin
        importar mayúsculas ni espacios. Las llamadas siguientes devuelven la
        misma instancia mientras el proveedor no cambie; si cambia a otro
        proveedor válido, se crea un cliente nuevo para ese proveedor y
        reemplaza al anterior (con su propio ``tokens_used`` en cero). Si
        falta la clave de API, o ``max_retries``, ``timeout`` o
        ``max_conversation_tokens`` están fuera de rango, el constructor del
        cliente lanza ``ValueError`` y el error se propaga desde aquí (con
        ambos proveedores).
        """
        provider = self._validate_provider(self.provider)
        if self._client is None or self._client_provider != provider:
            client_class = self.PROVIDERS[provider]
            self._client = client_class(
                config=self.config,
                max_retries=self.max_retries,
                timeout=self.timeout,
                max_conversation_tokens=self.max_conversation_tokens,
            )
            self._client_provider = provider
        return self._client
