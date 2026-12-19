"""Central configuration for the local Ollama model provider."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from urllib.parse import urlparse


class ModelConfigError(ValueError):
    """Raised when model configuration is missing or unsafe to use."""


def _env(name: str, fallback_name: str, default: str) -> str:
    return (os.getenv(name) or os.getenv(fallback_name) or default).strip()


def _float(value: str, name: str, *, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ModelConfigError(f"{name} must be a number") from exc
    if not math.isfinite(parsed) or parsed < minimum:
        raise ModelConfigError(f"{name} must be at least {minimum}")
    return parsed


def _non_negative_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ModelConfigError(f"{name} must be an integer") from exc
    if parsed < 0 or parsed > 5:
        raise ModelConfigError(f"{name} must be between 0 and 5")
    return parsed


@dataclass(frozen=True)
class ModelConfig:
    """Ollama connection and reliability settings.

    ``retry_limit`` is the number of retries after the initial model call, so
    the maximum number of calls is always bounded at six by validation.
    """

    base_url: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    temperature: float = 0.0
    timeout_seconds: float = 30.0
    retry_limit: int = 2

    @classmethod
    def from_env(cls) -> "ModelConfig":
        config = cls(
            base_url=_env("CORP_OLLAMA_BASE_URL", "OLLAMA_BASE_URL", cls.base_url),
            model=_env("CORP_OLLAMA_MODEL", "OLLAMA_MODEL", cls.model),
            temperature=_float(
                _env("CORP_OLLAMA_TEMPERATURE", "OLLAMA_TEMPERATURE", "0.0"),
                "CORP_OLLAMA_TEMPERATURE",
                minimum=0.0,
            ),
            timeout_seconds=_float(
                _env("CORP_OLLAMA_TIMEOUT_SECONDS", "OLLAMA_TIMEOUT_SECONDS", "30"),
                "CORP_OLLAMA_TIMEOUT_SECONDS",
                minimum=0.000001,
            ),
            retry_limit=_non_negative_int(
                _env("CORP_LLM_RETRY_LIMIT", "LLM_RETRY_LIMIT", "2"),
                "CORP_LLM_RETRY_LIMIT",
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ModelConfigError("Ollama base_url must be an http(s) URL")
        if not self.model:
            raise ModelConfigError("Ollama model name must not be empty")
        if not 0 <= self.temperature <= 2:
            raise ModelConfigError("temperature must be between 0 and 2")
        if self.timeout_seconds <= 0:
            raise ModelConfigError("timeout_seconds must be greater than zero")
        if not 0 <= self.retry_limit <= 5:
            raise ModelConfigError("retry_limit must be between 0 and 5")
