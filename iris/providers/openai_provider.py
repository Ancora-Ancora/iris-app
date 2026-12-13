"""OpenAI provider: the only vendor-specific code, on the Responses API."""

from __future__ import annotations

from typing import Any

import openai

from iris.config import Settings, require_api_key
from iris.harness.gateway import LLMProvider, ProviderError
from iris.schemas.llm import LLMResponse, ToolCall, Usage


class OpenAIProvider(LLMProvider):
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        if client is None:
            client = openai.OpenAI(api_key=require_api_key(settings), max_retries=0)
        self._client = client

    def complete(
        self, messages: list[dict[str, str]], tools: list[dict] | None = None
    ) -> LLMResponse:
        # `tools` is accepted for the contract and ignored in this step.
        system = [m["content"] for m in messages if m["role"] == "system"]
        request: dict[str, Any] = {
            "model": self._settings.model,
            "input": [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m["role"] != "system"
            ],
            "store": False,
        }
        if system:
            request["instructions"] = "\n\n".join(system)
        try:
            response = self._client.responses.create(**request)
        except openai.OpenAIError as exc:
            raise ProviderError(str(exc)) from exc
        return _normalize(response)


def _normalize(response: Any) -> LLMResponse:
    usage = getattr(response, "usage", None)
    tool_calls = [
        ToolCall(id=item.call_id, name=item.name, arguments=item.arguments)
        for item in getattr(response, "output", None) or []
        if getattr(item, "type", None) == "function_call"
    ]
    return LLMResponse(
        content=getattr(response, "output_text", None) or "",
        tool_calls=tool_calls,
        usage=Usage(usage.input_tokens, usage.output_tokens) if usage else Usage(0, 0),
        finish_reason="tool_calls" if tool_calls else _finish_reason(response),
    )


def _finish_reason(response: Any) -> str:
    status = getattr(response, "status", None)
    if status == "completed":
        return "stop"
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason == "max_output_tokens":
            return "length"
        if reason == "content_filter":
            return "content_filter"
    return "other"
