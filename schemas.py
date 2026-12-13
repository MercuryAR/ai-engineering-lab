"""Modelos de datos compartidos por los clientes LLM.

Define los mensajes del chat y la configuración de generación con Pydantic v2,
de forma independiente del proveedor (OpenAI, Anthropic, etc.). Validar aquí
evita trabajar con diccionarios anidados sin control.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    """Un mensaje de la conversación, inmutable una vez creado."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant"] = Field(
        description="Autor del mensaje: 'system', 'user' o 'assistant'.",
    )
    content: str = Field(
        min_length=1,
        description="Texto del mensaje; no puede estar vacío ni ser solo espacios.",
    )

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        """Rechaza contenido formado solo por espacios en blanco."""
        if not value.strip():
            raise ValueError("el contenido no puede estar vacío")
        return value


class ModelConfig(BaseModel):
    """Parámetros de generación comunes a todos los proveedores."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    model: str | None = Field(
        default=None,
        min_length=1,
        description="Nombre del modelo; None usa el modelo por defecto del proveedor.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Aleatoriedad de la respuesta, entre 0 y 2.",
    )
    max_tokens: int = Field(
        default=1024,
        gt=0,
        description="Máximo de tokens a generar; debe ser mayor que 0.",
    )

    @field_validator("model")
    @classmethod
    def model_not_blank(cls, value: str | None) -> str | None:
        """Si se indica un modelo, no puede ser solo espacios en blanco."""
        if value is not None and not value.strip():
            raise ValueError("el nombre del modelo no puede estar vacío")
        return value
