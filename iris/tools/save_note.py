"""save_note: adds a note to the store."""

import json
from collections.abc import Callable

from iris.mock_backend.store import Store
from iris.schemas.tools import RiskLevel, ToolSpec

SPEC = ToolSpec(
    name="save_note",
    description="Saves a note for the person, with optional tags. Taken from a file, it names the file.",
    parameters={
        "type": "object",
        "properties": {
            "content": {"type": "string", "minLength": 1, "description": "The note's text."},
            "tags": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "description": "Short labels for the note; leave out if there are none.",
            },
        },
        "required": ["content"],
        "additionalProperties": False,
    },
    risk=RiskLevel.SIDE_EFFECT,
)


def make(store: Store) -> Callable[..., str]:
    def save_note(content: str, tags: list[str] | None = None) -> str:
        note = store.add_note(content, tags or [])
        return json.dumps(note.model_dump(mode="json"), ensure_ascii=False)

    return save_note
