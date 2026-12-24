"""Anthropic provider: Claude behind the Gateway, on the Messages API."""

from __future__ import annotations

import base64
import json
from typing import Any

import anthropic

from iris.config import ConfigError, Settings
from iris.harness.gateway import LLMProvider, ProviderError
from iris.schemas.llm import LLMResponse, ToolCall, Usage

MAX_TOKENS = 16000
NO_CREDENTIALS_TEXT = "Could not resolve authentication method"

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
            try:
                client = anthropic.Anthropic(api_key=settings.api_key, max_retries=0)
            except anthropic.AnthropicError as exc:  # e.g. the profile does not exist
                raise ConfigError(str(exc)) from exc
        self._client = client

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> LLMResponse:
        system = [m["content"] for m in messages if m["role"] == "system"]
        request: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": MAX_TOKENS,
            "messages": _vendor_messages(messages),
        }
        if tools:
            request["tools"] = [
                {"name": t["name"], "description": t["description"],
                 "input_schema": t["parameters"]}
                for t in tools
            ]
        else:
            called = _called_names(messages)
            if called:
                # Claude rejects tool_use blocks without declared tools; declare the
                # minimum and switch them off.
                request["tools"] = [{"name": n, "input_schema": {"type": "object"}} for n in called]
                request["tool_choice"] = {"type": "none"}
        if system:
            request["system"] = "\n\n".join(system)
        try:
            response = self._client.messages.create(**request)
        except anthropic.AnthropicError as exc:  # CredentialsError is not an APIError
            raise ProviderError(str(exc)) from exc
        except TypeError as exc:
            if NO_CREDENTIALS_TEXT not in str(exc):  # the SDK wraps the text in quotes
                raise
            raise ConfigError(
                "no Claude credentials: set ANTHROPIC_API_KEY in the environment or "
                "in a .env file in the current directory, or sign in with "
                "`ant auth login`"
            ) from None
        return _normalize(response)


def _called_names(messages: list[dict[str, Any]]) -> list[str]:
    names = (c.name for m in messages for c in m.get("tool_calls") or [])
    return list(dict.fromkeys(names))


def _tool_input(arguments: str) -> dict:
    try:
        value = json.loads(arguments)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    return [
        {"type": "text", "text": part["text"]}
        if part["type"] == "text"
        else {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": part["mime_type"],
                "data": base64.b64encode(part["data"]).decode(),
            },
        }
        for part in content
    ]


def _vendor_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"],
                     "content": m["content"]}
            previous = out[-1] if out else None
            if previous and previous["role"] == "user" and previous.get("_results"):
                previous["content"].append(block)
            else:
                out.append({"role": "user", "content": [block], "_results": True})
            continue
        calls = m.get("tool_calls") or []
        if not calls:
            out.append({"role": role, "content": _content(m["content"])})
            continue
        blocks: list[dict[str, Any]] = []
        if m["content"].strip():
            blocks.append({"type": "text", "text": m["content"]})
        blocks.extend(
            {"type": "tool_use", "id": c.id, "name": c.name, "input": _tool_input(c.arguments)}
            for c in calls
        )
        out.append({"role": role, "content": blocks})
    for m in out:
        m.pop("_results", None)
    return out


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
        finish_reason=_FINISH_REASONS.get(getattr(response, "stop_reason", None), "other"),
    )
