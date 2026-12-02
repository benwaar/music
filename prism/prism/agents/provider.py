"""Multi-provider LLM client configuration.

Supports three backends:
- ollama: local Ollama server (default for dev)
- claude: Anthropic via direct API or gateway
- glm: GLM via OpenAI-compatible gateway

Config loaded from .env / environment variables.
"""

import os

from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_ai import models
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

load_dotenv()


class ProviderConfig(BaseModel, frozen=True):
    """All provider settings loaded from environment."""

    provider: str = "ollama"
    ollama_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2"
    claude_model: str = "claude-3-5-sonnet-20241022"
    claude_api_key: str = ""
    claude_base_url: str = ""
    glm_url: str = ""
    glm_model: str = "glm-4"
    glm_api_key: str = ""


def load_provider_config() -> ProviderConfig:
    """Read provider config from environment / .env file."""
    return ProviderConfig(
        provider=os.getenv("PRISM_PROVIDER", "ollama"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        claude_model=os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022"),
        claude_api_key=os.getenv("CLAUDE_API_KEY", ""),
        claude_base_url=os.getenv("CLAUDE_BASE_URL", ""),
        glm_url=os.getenv("GLM_URL", ""),
        glm_model=os.getenv("GLM_MODEL", "glm-4"),
        glm_api_key=os.getenv("GLM_API_KEY", ""),
    )


def get_model(config: ProviderConfig | None = None) -> models.Model:
    """Return the pydantic-ai Model for the configured provider."""
    cfg = config or load_provider_config()

    if cfg.provider == "claude":
        if cfg.claude_base_url:
            provider = AnthropicProvider(
                api_key=cfg.claude_api_key or None,
                base_url=cfg.claude_base_url,
            )
            return AnthropicModel(cfg.claude_model, provider=provider)
        return AnthropicModel(cfg.claude_model)

    if cfg.provider == "glm":
        provider_glm = OpenAIProvider(
            base_url=cfg.glm_url or None,
            api_key=cfg.glm_api_key or None,
        )
        return OpenAIChatModel(cfg.glm_model, provider=provider_glm)

    # Default: ollama (local)
    provider_ollama = OpenAIProvider(
        base_url=cfg.ollama_url,
        api_key="ollama",
    )
    return OpenAIChatModel(cfg.ollama_model, provider=provider_ollama)
