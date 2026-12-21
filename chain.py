"""Pipeline de extracción técnica con LangChain (LCEL), Módulo 2.

``create_chat_model()`` crea el modelo de chat de LangChain (``ChatOpenAI`` o
``ChatAnthropic``) reutilizando la configuración del Módulo 1: el proveedor,
los reintentos y el tiempo de espera los resuelve ``AsyncLLMManager``, y el
modelo por defecto es el de cada cliente. Importar este módulo no lee el
``.env``, no crea clientes ni realiza llamadas de red.
"""

import os
import warnings

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from anthropic_client import AnthropicClient
from llm_manager import AsyncLLMManager
from openai_client import OpenAIClient
from schemas import ModelConfig

EXTRACTION_TEMPERATURE = 0.0
"""Temperatura por defecto del pipeline: la extracción debe ser lo más estable posible."""


def create_chat_model(
    provider: str | None = None,
    config: ModelConfig | None = None,
) -> BaseChatModel:
    """Crea el modelo de chat de LangChain del proveedor configurado.

    ``provider`` en ``None`` usa ``LLM_PROVIDER``; también se aplican
    ``LLM_MAX_RETRIES`` y ``LLM_TIMEOUT``. ``config`` en ``None`` usa los
    valores por defecto de ``ModelConfig`` con ``EXTRACTION_TEMPERATURE``.

    Diferencias entre proveedores:

    - OpenAI: con el modelo por defecto se envía ``reasoning_effort="none"``.
      Sin eso, ``ChatOpenAI`` descarta en silencio ``temperature`` en los
      modelos ``gpt-5*``. Con otro modelo ``gpt-5*`` la descarta igual.
    - Anthropic: ``temperature`` no se envía, porque la API la rechaza (ver
      ``AnthropicClient``). Si ``config`` trae una distinta del valor por
      defecto se emite el mismo ``UserWarning`` que en el Módulo 1.

    ``LLM_MAX_CONVERSATION_TOKENS`` no se aplica: ese control vive en los
    clientes del Módulo 1.

    Lanza ``ValueError`` si el proveedor o alguna variable no son válidos, o si
    falta la API key.
    """
    manager = AsyncLLMManager(provider=provider)
    client_class = manager.PROVIDERS[manager.provider]
    settings = config if config is not None else ModelConfig(temperature=EXTRACTION_TEMPERATURE)
    model = settings.model or client_class.DEFAULT_MODEL
    common = {
        "model": model,
        "max_tokens": settings.max_tokens,
        "max_retries": (
            client_class.MAX_RETRIES if manager.max_retries is None else manager.max_retries
        ),
        "timeout": client_class.TIMEOUT if manager.timeout is None else manager.timeout,
    }

    if client_class is OpenAIClient:
        _require_api_key("OPENAI_API_KEY", OpenAIClient.PROVIDER_NAME)
        extra = {"reasoning_effort": "none"} if model == OpenAIClient.DEFAULT_MODEL else {}
        return ChatOpenAI(**common, temperature=settings.temperature, **extra)

    if client_class is AnthropicClient:
        _require_api_key("ANTHROPIC_API_KEY", AnthropicClient.PROVIDER_NAME)
        default_temperature = ModelConfig.model_fields["temperature"].default
        if config is not None and config.temperature != default_temperature:
            warnings.warn(
                AnthropicClient.TEMPERATURE_WARNING.format(temperature=config.temperature),
                UserWarning,
                stacklevel=2,
            )
        return ChatAnthropic(**common, effort=AnthropicClient.EFFORT)

    raise NotImplementedError(
        f"El proveedor {manager.provider!r} no tiene un modelo de LangChain asociado"
    )


def _require_api_key(name: str, provider_name: str) -> None:
    """Lanza ``ValueError`` si falta la variable con la API key.

    ``ChatAnthropic`` se crea sin error aunque falte y recién fallaría en la
    primera llamada; así ambos proveedores fallan igual y con el mismo mensaje
    que los clientes del Módulo 1.
    """
    if not (os.getenv(name) or "").strip():
        raise ValueError(f"Falta la API key de {provider_name}: define {name} en el .env")
