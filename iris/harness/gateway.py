"""Gateway: the vendor-neutral LLM interface and the provider registry."""

from __future__ import annotations

import abc
import importlib
from collections.abc import Callable
from typing import Any

from iris.config import Settings
from iris.schemas.llm import LLMResponse


class ProviderError(Exception):
    """A provider call failed; the message is safe to show to the user."""


class LLMProvider(abc.ABC):
    @abc.abstractmethod
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> LLMResponse:
        """Send the conversation to the model and return a normalized response.

        Neutral message format, translated by each provider to its vendor:
        - {"role": "system" | "user", "content": str}
          where the content of a user may also be a list of parts, in order:
          {"type": "text", "text": str} and {"type": "image", "mime_type": str, "data": bytes}
        - {"role": "assistant", "content": str, "tool_calls": list[ToolCall]}; the key
          is optional and the content may be blank when calls are present
        - {"role": "tool", "tool_call_id": str, "content": str}, the outcome of one call
        A tool offered to the model is {"name", "description", "parameters"}, with
        `parameters` a JSON Schema object. No tools (None or empty) means none offered.
        """


ProviderFactory = Callable[[Settings], LLMProvider]

_REGISTRY: dict[str, str | ProviderFactory] = {
    "openai": "iris.providers.openai_provider:OpenAIProvider",
    "anthropic": "iris.providers.anthropic_provider:AnthropicProvider",
}


def register_provider(name: str, factory: ProviderFactory) -> None:
    _REGISTRY[name] = factory


def create_provider(settings: Settings) -> LLMProvider:
    name = settings.provider
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown provider '{name}': known providers are {known}")
    entry = _REGISTRY[name]
    if isinstance(entry, str):
        module_name, _, attr = entry.partition(":")
        try:
            entry = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"provider '{name}' cannot be loaded: {exc}") from exc
    return entry(settings)
