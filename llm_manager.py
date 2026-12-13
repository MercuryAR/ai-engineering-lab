"""Gestor de proveedores LLM: elige el cliente según la configuración.

``AsyncLLMManager`` es la versión ampliada de un ``LLMFactory``: a partir del
nombre del proveedor (``openai`` o ``anthropic``), indicado como argumento o
en la variable ``LLM_PROVIDER`` del archivo ``.env``, devuelve el cliente
asíncrono que corresponde. Importar este módulo no lee el ``.env``, no crea
clientes ni realiza llamadas de red.
"""

import os

from dotenv import load_dotenv

from anthropic_client import AnthropicClient
from base_client import BaseLLMClient
from openai_client import OpenAIClient
from schemas import ModelConfig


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
        ``ValueError`` si el proveedor falta o no es válido.
        """
        load_dotenv()
        if provider is None:
            provider = os.getenv("LLM_PROVIDER")

        valid = ", ".join(sorted(self.PROVIDERS))
        normalized = (provider or "").strip().lower()
        if not normalized:
            raise ValueError(
                "No se indicó el proveedor de LLM. Define la variable "
                f"LLM_PROVIDER en el archivo .env con uno de: {valid}"
            )
        if normalized not in self.PROVIDERS:
            raise ValueError(
                f"Proveedor de LLM no válido: {provider!r}. "
                f"Las opciones válidas son: {valid}"
            )

        self.provider = normalized
        self.config = config
        self._client: BaseLLMClient | None = None

    def get_client(self) -> BaseLLMClient:
        """Devuelve el cliente del proveedor, creándolo solo la primera vez.

        Las llamadas siguientes devuelven la misma instancia. Si falta la
        clave de API, con OpenAI el error del SDK se propaga desde aquí; con
        Anthropic el cliente se crea y el error aparece en la primera
        solicitud.
        """
        if self._client is None:
            client_class = self.PROVIDERS[self.provider]
            self._client = client_class(config=self.config)
        return self._client
