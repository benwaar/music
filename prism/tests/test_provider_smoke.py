"""Smoke tests for multi-provider config — no real API keys or running servers needed."""

import pytest
from pytest import MonkeyPatch

from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel

from prism.agents.provider import ProviderConfig, get_model, load_provider_config

# ---------------------------------------------------------------------------
# get_model — model type per provider
# ---------------------------------------------------------------------------


def test_ollama_config_creates_model() -> None:
    cfg = ProviderConfig(provider="ollama", ollama_url="http://localhost:11434/v1", ollama_model="llama3.2")
    model = get_model(cfg)
    assert isinstance(model, OpenAIChatModel)


def test_claude_config_creates_model(monkeypatch: MonkeyPatch) -> None:
    # Ensure no real key leaks in from environment
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fake-key-for-smoke-test")
    cfg = ProviderConfig(provider="claude", claude_model="claude-3-5-sonnet-20241022", claude_api_key="sk-fake")
    model = get_model(cfg)
    assert isinstance(model, AnthropicModel)


def test_claude_gateway_config_creates_model(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fake-key-for-smoke-test")
    cfg = ProviderConfig(
        provider="claude",
        claude_model="claude-3-5-sonnet-20241022",
        claude_api_key="sk-fake",
        claude_base_url="https://gateway.example.com",
    )
    model = get_model(cfg)
    assert isinstance(model, AnthropicModel)


def test_glm_config_creates_model() -> None:
    cfg = ProviderConfig(
        provider="glm",
        glm_url="https://glm.example.com/v1",
        glm_model="glm-4",
        glm_api_key="fake-glm-key",
    )
    model = get_model(cfg)
    assert isinstance(model, OpenAIChatModel)


# ---------------------------------------------------------------------------
# load_provider_config — env var defaults
# ---------------------------------------------------------------------------

_PROVIDER_ENV_VARS = [
    "PRISM_PROVIDER",
    "OLLAMA_URL",
    "OLLAMA_MODEL",
    "CLAUDE_MODEL",
    "CLAUDE_API_KEY",
    "CLAUDE_BASE_URL",
    "GLM_URL",
    "GLM_MODEL",
    "GLM_API_KEY",
]


def test_load_provider_config_defaults(monkeypatch: MonkeyPatch) -> None:
    for var in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    cfg = load_provider_config()

    assert cfg.provider == "ollama"
    assert cfg.ollama_url == "http://localhost:11434/v1"
    assert cfg.ollama_model == "llama3.2"
    assert cfg.claude_api_key == ""
    assert cfg.claude_base_url == ""
    assert cfg.glm_url == ""
    assert cfg.glm_model == "glm-4"
    assert cfg.glm_api_key == ""


# ---------------------------------------------------------------------------
# ProviderConfig — immutability
# ---------------------------------------------------------------------------


def test_provider_config_is_frozen() -> None:
    cfg = ProviderConfig()
    with pytest.raises(Exception):
        cfg.provider = "claude"  # type: ignore[misc]
