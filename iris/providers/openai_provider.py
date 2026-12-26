"""OpenAI provider: the only vendor-specific code, on the Responses API."""

from __future__ import annotations

import base64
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
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> LLMResponse:
        system = [m["content"] for m in messages if m["role"] == "system"]
        request: dict[str, Any] = {
            "model": self._settings.model,
            "input": _input_items(messages),
            "store": False,
        }
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "strict": False,
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                }
                for t in tools
            ]
        if system:
            request["instructions"] = "\n\n".join(system)
        try:
            response = self._client.responses.create(**request)
        except openai.OpenAIError as exc:
            raise ProviderError(str(exc)) from exc
        return _normalize(response)


def _input_items(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "tool":
            items.append(
                {"type": "function_call_output", "call_id": m["tool_call_id"],
                 "output": m["content"]}
            )
            continue
        calls = m.get("tool_calls") or []
        if not calls or not isinstance(m["content"], str) or m["content"].strip():
            items.append({"role": role, "content": _content(m["content"])})
        items.extend(
            {"type": "function_call", "call_id": c.id, "name": c.name, "arguments": c.arguments}
            for c in calls
        )
    return items


def _content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    return [
        {"type": "input_text", "text": part["text"]}
        if part["type"] == "text"
        else {
            "type": "input_image",
            "image_url": f"data:{part['mime_type']};base64,{base64.b64encode(part['data']).decode()}",
        }
        for part in content
    ]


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
        finish_reason=_finish_reason(response, bool(tool_calls)),
    )


def _finish_reason(response: Any, has_calls: bool) -> str:
    status = getattr(response, "status", None)
    if status == "completed":
        return "tool_calls" if has_calls else "stop"
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason == "max_output_tokens":
            return "length"
        if reason == "content_filter":
            return "content_filter"
    return "other"
