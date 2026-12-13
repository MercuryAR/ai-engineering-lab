"""Tests de validación de los modelos Pydantic ``ChatMessage`` y ``ModelConfig``."""

import pytest
from pydantic import ValidationError

from schemas import ChatMessage, ModelConfig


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
