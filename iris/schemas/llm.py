"""Canonical, vendor-neutral LLM response schemas."""

from dataclasses import dataclass, field

FINISH_REASONS: tuple[str, ...] = ("stop", "length", "tool_calls", "content_filter", "other")


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as returned by the model


@dataclass(frozen=True, kw_only=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage
    finish_reason: str
