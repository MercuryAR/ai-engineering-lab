"""Gestor de proveedores LLM: elige el cliente según la configuración.

``AsyncLLMManager`` es la versión ampliada de un ``LLMFactory``: a partir del
nombre del proveedor (``openai`` o ``anthropic``), indicado como argumento o
en la variable ``LLM_PROVIDER`` del archivo ``.env``, devuelve el cliente
asíncrono que corresponde. Importar este módulo no lee el ``.env``, no crea
clientes ni realiza llamadas de red.
"""

import os
import reprlib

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
    (por ejemplo ``main.py``) siga funcionando sin cambios. Se usa tanto para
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
    """

    PROVIDERS: dict[str, type[BaseLLMClient]] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }
    """Proveedores admitidos: nombre en minúsculas -> clase del cliente."""

    def __init__(
        self,
        provider: str | None = None,
        config: ModelConfig | None = None,
    ) -> None:
        """Valida el proveedor y guarda la configuración para el cliente.

        Siempre carga el ``.env`` con ``load_dotenv()`` (sin sobrescribir
        variables ya definidas en el entorno), así las claves de API quedan
        disponibles para el SDK. Si ``provider`` es ``None`` usa
        ``LLM_PROVIDER``; un ``provider`` explícito tiene prioridad. Lanza
        ``UnsupportedProviderError`` (subclase de ``ValueError``) si el
        proveedor falta o no es válido.
        """
        load_dotenv()
        if provider is None:
            provider = os.getenv("LLM_PROVIDER")

        self.provider = self._validate_provider(provider)
        self.config = config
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

    def get_client(self) -> BaseLLMClient:
        """Devuelve el cliente del proveedor, creándolo solo la primera vez.

        Antes de usarlo vuelve a validar ``self.provider``, por si se cambió
        después de crear el gestor: un valor inválido lanza
        ``UnsupportedProviderError`` y se acepta cualquier valor válido sin
        importar mayúsculas ni espacios. Las llamadas siguientes devuelven la
        misma instancia mientras el proveedor no cambie; si cambia a otro
        proveedor válido, se crea un cliente nuevo para ese proveedor y
        reemplaza al anterior. Si falta la clave de API, el constructor del
        cliente lanza ``ValueError`` y el error se propaga desde aquí (con
        ambos proveedores).
        """
        provider = self._validate_provider(self.provider)
        if self._client is None or self._client_provider != provider:
            client_class = self.PROVIDERS[provider]
            self._client = client_class(config=self.config)
            self._client_provider = provider
        return self._client
