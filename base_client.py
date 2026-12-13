"""Clase base abstracta para los clientes LLM asíncronos.

Define el contrato común que deben cumplir todos los proveedores (OpenAI,
Anthropic, etc.): ``generate()`` devuelve la respuesta completa y ``stream()``
entrega los tokens a medida que llegan. Este módulo no importa ningún SDK ni
realiza llamadas de red; solo describe la interfaz.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig


class BaseLLMClient(ABC):
    """Interfaz asíncrona común para cualquier proveedor de LLM.

    Las subclases deben implementar ``generate()`` y ``stream()``. La
    configuración recibida en el constructor se usa por defecto, y cada
    llamada puede sobrescribirla con su propio ``ModelConfig``.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        """Guarda una copia de la configuración por defecto del cliente."""
        self.config = config.model_copy() if config is not None else ModelConfig()

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        config: ModelConfig | None = None,
    ) -> str:
        """Envía la conversación y devuelve el texto completo de la respuesta."""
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
