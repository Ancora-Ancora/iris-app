"""Gateway: the vendor-neutral LLM interface and the provider registry."""

from __future__ import annotations

import abc
import importlib
from collections.abc import Callable

from iris.config import Settings
from iris.schemas.llm import LLMResponse


class ProviderError(Exception):
    """A provider call failed; the message is safe to show to the user."""


class LLMProvider(abc.ABC):
    @abc.abstractmethod
    def complete(
        self, messages: list[dict[str, str]], tools: list[dict] | None = None
    ) -> LLMResponse:
        """Send the conversation to the model and return a normalized response."""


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
