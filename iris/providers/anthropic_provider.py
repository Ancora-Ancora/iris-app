"""Anthropic provider: Claude behind the Gateway, on the Messages API."""

from __future__ import annotations

import json
from typing import Any

import anthropic

from iris.config import ConfigError, Settings
from iris.harness.gateway import LLMProvider, ProviderError
from iris.schemas.llm import LLMResponse, ToolCall, Usage

MAX_TOKENS = 16000
NO_CREDENTIALS_PREFIX = "Could not resolve authentication method"

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
    "tool_use": "tool_calls",
}


class AnthropicProvider(LLMProvider):
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        if client is None:
            # No key check here: without one the SDK resolves credentials itself
            # (auth token, `ant auth login` profile).
            client = anthropic.Anthropic(api_key=settings.api_key, max_retries=0)
        self._client = client

    def complete(
        self, messages: list[dict[str, str]], tools: list[dict] | None = None
    ) -> LLMResponse:
        # `tools` is accepted for the contract and ignored in this step.
        system = [m["content"] for m in messages if m["role"] == "system"]
        request: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": MAX_TOKENS,
            "messages": [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m["role"] != "system"
            ],
        }
        if system:
            request["system"] = "\n\n".join(system)
        try:
            response = self._client.messages.create(**request)
        except anthropic.APIError as exc:
            raise ProviderError(str(exc)) from exc
        except TypeError as exc:
            if not str(exc).startswith(NO_CREDENTIALS_PREFIX):
                raise
            raise ConfigError(
                "no Claude credentials: set ANTHROPIC_API_KEY in the environment or "
                "in a .env file in the current directory, or sign in with "
                "`ant auth login`"
            ) from None
        return _normalize(response)


def _normalize(response: Any) -> LLMResponse:
    usage = getattr(response, "usage", None)
    blocks = getattr(response, "content", None) or []
    tool_calls = [
        ToolCall(id=b.id, name=b.name, arguments=json.dumps(b.input))
        for b in blocks
        if getattr(b, "type", None) == "tool_use"
    ]
    text = "".join(
        getattr(b, "text", None) or "" for b in blocks if getattr(b, "type", None) == "text"
    )
    return LLMResponse(
        content=text,
        tool_calls=tool_calls,
        usage=Usage(usage.input_tokens, usage.output_tokens) if usage else Usage(0, 0),
        finish_reason="tool_calls"
        if tool_calls
        else _FINISH_REASONS.get(getattr(response, "stop_reason", None), "other"),
    )
