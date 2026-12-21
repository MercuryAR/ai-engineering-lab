"""Tests de validación de los modelos Pydantic de ``schemas.py``."""

import json

import pytest
from pydantic import ValidationError

from schemas import ChatMessage, ExtraccionTecnica, ModelConfig, NivelCriticidad


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_chat_message_accepts_valid_roles(role):
    message = ChatMessage(role=role, content="hola")
    assert (message.role, message.content) == (role, "hola")


@pytest.mark.parametrize(
    "data",
    [
        {"role": "tool", "content": "hola"},  # rol no admitido
        {"role": "user", "content": ""},  # contenido vacío
        {"role": "user", "content": "   "},  # solo espacios
        {"role": "user", "content": "hola", "name": "x"},  # campo extra
    ],
)
def test_chat_message_rejects_invalid_data(data):
    with pytest.raises(ValidationError):
        ChatMessage(**data)


def test_chat_message_is_immutable():
    message = ChatMessage(role="user", content="hola")
    with pytest.raises(ValidationError):
        message.content = "otro"


def test_model_config_defaults_and_valid_values():
    assert ModelConfig().model_dump() == {"model": None, "temperature": 0.7, "max_tokens": 1024}
    config = ModelConfig(model="m", temperature=2.0, max_tokens=1)
    assert (config.temperature, config.max_tokens) == (2.0, 1)


@pytest.mark.parametrize(
    "data",
    [
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"max_tokens": 0},
        {"model": "  "},
        {"top_p": 0.5},  # campo extra
    ],
)
def test_model_config_rejects_invalid_data(data):
    with pytest.raises(ValidationError):
        ModelConfig(**data)


def test_model_config_validates_assignment():
    config = ModelConfig()
    with pytest.raises(ValidationError):
        config.max_tokens = 0
    with pytest.raises(ValidationError):
        config.temperature = 5


# Ejemplo de salida esperada de la consigna del Módulo 2.
EXTRACCION = {
    "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
    "nivel_de_criticidad": "alta",
    "resumen_tecnico": (
        "API con caché en Redis y persistencia en PostgreSQL; cuello de botella en "
        "conexiones concurrentes."
    ),
}


def test_extraccion_accepts_expected_json_and_round_trips():
    raw = json.dumps(EXTRACCION)
    result = ExtraccionTecnica.model_validate_json(raw)
    assert result.nivel_de_criticidad is NivelCriticidad.ALTA
    assert json.loads(result.model_dump_json()) == EXTRACCION


@pytest.mark.parametrize("nivel", ["baja", "media", "alta", "Alta", " MEDIA "])
def test_extraccion_accepts_every_level_ignoring_case(nivel):
    result = ExtraccionTecnica(**{**EXTRACCION, "nivel_de_criticidad": nivel})
    assert result.nivel_de_criticidad is NivelCriticidad(nivel.strip().lower())


def test_extraccion_strips_surrounding_spaces():
    data = {**EXTRACCION, "tecnologias": [" Redis "], "resumen_tecnico": " Caché.\n"}
    result = ExtraccionTecnica(**data)
    assert (result.tecnologias, result.resumen_tecnico) == (["Redis"], "Caché.")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tecnologias", []),
        ("tecnologias", ["Redis", "  "]),
        ("tecnologias", "Redis"),  # texto en lugar de lista
        ("nivel_de_criticidad", "crítica"),
        ("nivel_de_criticidad", None),
        ("resumen_tecnico", ""),
        ("resumen_tecnico", "   "),
        ("confianza", 0.9),  # campo extra
    ],
)
def test_extraccion_rejects_invalid_data(field, value):
    with pytest.raises(ValidationError) as excinfo:
        ExtraccionTecnica(**{**EXTRACCION, field: value})
    assert excinfo.value.errors()[0]["loc"][0] == field


def test_extraccion_removes_repeated_technologies():
    names = ["Redis", "redis", "Kafka", " REDIS ", "Kafka"]
    assert ExtraccionTecnica(**{**EXTRACCION, "tecnologias": names}).tecnologias == [
        "Redis", "Kafka",
    ]


@pytest.mark.parametrize("field", list(EXTRACCION))
def test_extraccion_requires_every_field(field):
    data = {key: value for key, value in EXTRACCION.items() if key != field}
    with pytest.raises(ValidationError):
        ExtraccionTecnica(**data)


def test_extraccion_schema_describes_every_field():
    properties = ExtraccionTecnica.model_json_schema()["properties"]
    assert set(properties) == set(EXTRACCION)
    assert all(prop.get("description") for prop in properties.values())
    # Con minItems el proveedor obligaría al modelo a inventar una tecnología.
    assert "minItems" not in properties["tecnologias"]
