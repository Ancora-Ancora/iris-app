"""remember: writes a Memory."""

import json
from collections.abc import Callable

from iris.harness.memory import MemoryStore
from iris.harness.now import local_now
from iris.schemas.memory import MemoryEntry
from iris.schemas.tools import RiskLevel, ToolSpec

KINDS = ("event", "decision", "person", "detail")
SOURCE = "conversation"

SPEC = ToolSpec(
    name="remember",
    description=(
        "Remembers one event, decision or detail that will be useful in a later conversation. Write a "
        "full sentence that can be understood alone, with names and dates. Do not use it for what is "
        "always true of the person (that is update_profile), for notes the person asks for (save_note), "
        "for passing remarks, or for passwords and codes."
    ),
    parameters={
        "type": "object",
        "properties": {
            "content": {
                "type": "string", "minLength": 1, "maxLength": 500, "description": "What to remember.",
            },
            "kind": {"type": "string", "enum": list(KINDS), "description": "What it is."},
        },
        "required": ["content", "kind"],
        "additionalProperties": False,
    },
    risk=RiskLevel.SIDE_EFFECT,
)  # fmt: skip


def make(memory: MemoryStore) -> Callable[..., str]:
    def remember(content: str, kind: str) -> str:
        entry = MemoryEntry(content=content, kind=kind, source=SOURCE, created_at=local_now())
        ref = memory.remember(entry)
        return json.dumps({"id": ref, "content": entry.content, "kind": kind}, ensure_ascii=False)

    return remember
