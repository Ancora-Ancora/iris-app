"""Cheap, deterministic token estimate: ceil(UTF-8 bytes / 3)."""

import json
from collections.abc import Sequence

from iris.schemas.context import Message

_OVERHEAD = 4


def bytes_to_tokens(size: int) -> int:
    """The one rounding rule: ceil(bytes / 3)."""
    return -(-size // 3)


def estimate(text: str) -> int:
    return bytes_to_tokens(len(text.encode("utf-8", errors="surrogatepass")))


def message_tokens(message: Message) -> int:
    total = _OVERHEAD + estimate(message.content)
    if message.tool_call_id is not None:
        total += estimate(message.tool_call_id)
    for call in message.tool_calls:
        total += _OVERHEAD + estimate(call.id) + estimate(call.name) + estimate(call.arguments)
    return total


def tools_tokens(tools: Sequence[dict]) -> int:
    return sum(estimate(json.dumps(tool, ensure_ascii=False)) for tool in tools)
