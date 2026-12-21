"""Modelos de datos del proyecto.

Define con Pydantic v2, de forma independiente del proveedor (OpenAI,
Anthropic, etc.), los mensajes del chat y la configuración de generación
(Módulo 1), y el objeto que devuelve el pipeline de extracción técnica
(Módulo 2). Validar aquí evita trabajar con diccionarios anidados sin control.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError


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


class NivelCriticidad(StrEnum):
    """Niveles de criticidad que puede asignar el pipeline de extracción."""

    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


NO_TECHNOLOGIES = "sin_tecnologias"
"""Tipo del error de validación de una lista de tecnologías vacía.

Tiene un tipo propio para distinguirlo de un error de formato: el modelo
respondió bien, pero el texto no nombra ninguna tecnología.
"""


class ExtraccionTecnica(BaseModel):
    """Información técnica extraída de un texto, como un log o una arquitectura."""

    # La descripción de la clase y las de los campos se envían al modelo como
    # parte del esquema: son instrucciones de extracción, no solo documentación.
    model_config = ConfigDict(extra="forbid")

    tecnologias: list[str] = Field(
        description=(
            "Tecnologías nombradas en el texto (lenguajes, frameworks, bases de datos, "
            "servicios), sin repetir. No incluir ninguna que el texto no mencione."
        ),
    )
    nivel_de_criticidad: NivelCriticidad = Field(
        description="Criticidad de la situación descrita: 'baja', 'media' o 'alta'.",
    )
    resumen_tecnico: str = Field(
        description="Resumen técnico del texto en una o dos oraciones, en español.",
    )

    # Los valores vacíos se rechazan con validadores y no con ``min_length``:
    # - no todos los proveedores admiten ``minLength`` en el esquema;
    # - con ``minItems: 1`` el proveedor obliga al modelo a completar la lista, y
    #   ante un texto sin tecnologías tendría que inventar una. Así puede
    #   devolverla vacía y el error se detecta aquí.
    @field_validator("tecnologias")
    @classmethod
    def tecnologias_not_blank(cls, value: list[str]) -> list[str]:
        """Quita espacios y repetidas; rechaza una lista vacía o con nombres vacíos.

        Las repetidas se comparan sin distinguir mayúsculas y queda la primera.
        """
        if not value:
            raise PydanticCustomError(NO_TECHNOLOGIES, "debe haber al menos una tecnología")
        cleaned = [item.strip() for item in value]
        if not all(cleaned):
            raise ValueError("las tecnologías no pueden ser textos vacíos")
        unique: dict[str, str] = {}
        for item in cleaned:
            unique.setdefault(item.casefold(), item)
        return list(unique.values())

    @field_validator("nivel_de_criticidad", mode="before")
    @classmethod
    def nivel_ignore_case(cls, value: object) -> object:
        """Acepta el nivel sin distinguir mayúsculas (``"Alta"`` -> ``"alta"``).

        Los proveedores no garantizan las mayúsculas de los valores de un enum.
        """
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("resumen_tecnico")
    @classmethod
    def resumen_not_blank(cls, value: str) -> str:
        """Quita espacios sobrantes y rechaza un resumen vacío."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("el resumen técnico no puede estar vacío")
        return cleaned
