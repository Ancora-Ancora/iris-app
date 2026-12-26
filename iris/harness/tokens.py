"""Cheap, deterministic token estimate: ceil(UTF-8 bytes / 3), and for an image its squares of 32 pixels."""

import json
from collections.abc import Sequence

from iris.schemas.context import Message
from iris.schemas.media import Content

_OVERHEAD = 4


def bytes_to_tokens(size: int) -> int:
    """The one rounding rule: ceil(bytes / 3)."""
    return -(-size // 3)


def estimate(text: str) -> int:
    return bytes_to_tokens(len(text.encode("utf-8", errors="surrogatepass")))


def image_tokens(width: int, height: int) -> int:
    """Its squares of 32 pixels a side, times 1.2, rounded up."""
    squares = -(-width // 32) * -(-height // 32)
    return -(-squares * 6 // 5)


def _content_tokens(content: Content) -> int:
    if isinstance(content, str):
        return estimate(content)
    return sum(
        estimate(part.payload) if part.kind == "text" else image_tokens(part.payload["width"], part.payload["height"])
        for part in content
    )


def message_tokens(message: Message) -> int:
    total = _OVERHEAD + _content_tokens(message.content)
    if message.tool_call_id is not None:
        total += estimate(message.tool_call_id)
    for call in message.tool_calls:
        total += _OVERHEAD + estimate(call.id) + estimate(call.name) + estimate(call.arguments)
    return total


def tools_tokens(tools: Sequence[dict]) -> int:
    return sum(estimate(json.dumps(tool, ensure_ascii=False)) for tool in tools)
