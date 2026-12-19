"""Shared Ollama structured-output runner with bounded recovery."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import ModelConfig


logger = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredModel(Protocol):
    def invoke(self, prompt: Any) -> Any: ...


class StructuredOutputError(RuntimeError):
    """Raised when no validated output can be obtained within the retry bound."""


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, character in enumerate(cleaned):
            if character not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(cleaned[index:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("model output did not contain valid JSON")


def coerce_structured_output(raw: Any, schema: type[SchemaT]) -> SchemaT:
    """Normalize LangChain/Pydantic/dict/string output and validate it."""

    if isinstance(raw, schema):
        return schema.model_validate(raw.model_dump())
    if isinstance(raw, BaseModel):
        raw = raw.model_dump()
    elif hasattr(raw, "content"):
        raw = raw.content
    if isinstance(raw, str):
        raw = _extract_json(raw)
    if not isinstance(raw, dict):
        raise ValueError("model output must be a JSON object")
    return schema.model_validate(raw)


def _is_timeout(exc: Exception) -> bool:
    return "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()


class OllamaStructuredClient:
    """Create one LangChain Ollama structured model per schema and invoke it safely."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        model_factory: Callable[[type[BaseModel]], StructuredModel] | None = None,
    ) -> None:
        self.config = config or ModelConfig.from_env()
        self.config.validate()
        self._model_factory = model_factory

    def _structured_model(self, schema: type[BaseModel]) -> StructuredModel:
        if self._model_factory is not None:
            return self._model_factory(schema)
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:  # pragma: no cover - dependency packaging path
            raise StructuredOutputError(
                "langchain-ollama is required for the Ollama model provider"
            ) from exc
        model = ChatOllama(
            base_url=self.config.base_url,
            model=self.config.model,
            temperature=self.config.temperature,
            timeout=self.config.timeout_seconds,
        )
        return model.with_structured_output(schema)

    def invoke(
        self,
        *,
        schema: type[SchemaT],
        prompt: Any,
        fallback: Callable[[], SchemaT],
        post_validate: Callable[[SchemaT], SchemaT] | None = None,
    ) -> SchemaT:
        """Invoke with at most ``retry_limit + 1`` calls, then fail closed."""

        try:
            model = self._structured_model(schema)
        except Exception as exc:
            logger.warning("structured model unavailable schema=%s error=%s", schema.__name__, type(exc).__name__)
            return fallback()

        for attempt in range(self.config.retry_limit + 1):
            try:
                output = coerce_structured_output(model.invoke(prompt), schema)
                if post_validate is not None:
                    output = post_validate(output)
                return output
            except (ValidationError, ValueError, TypeError) as exc:
                logger.warning(
                    "structured output validation failed schema=%s attempt=%d error=%s",
                    schema.__name__,
                    attempt + 1,
                    type(exc).__name__,
                )
            except Exception as exc:
                logger.warning(
                    "structured model call failed schema=%s attempt=%d kind=%s error=%s",
                    schema.__name__,
                    attempt + 1,
                    "timeout" if _is_timeout(exc) else "unavailable",
                    type(exc).__name__,
                )
        return fallback()
