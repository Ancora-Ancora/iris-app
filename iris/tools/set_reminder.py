"""set_reminder: adds a reminder to the store."""

import json
from collections.abc import Callable

from iris.mock_backend.store import Store
from iris.schemas.domain import parse_instant
from iris.schemas.tools import RiskLevel, ToolError, ToolSpec

SPEC = ToolSpec(
    name="set_reminder",
    description=(
        "Sets a reminder. due_at needs a date and a time with UTC offset (for example "
        "2026-01-20T10:00:00+01:00), worked out from the current date. If the person gave no "
        "time, ask them instead of calling this tool. Taken from a file, its text names the file."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 1, "description": "What to remind."},
            "due_at": {
                "type": "string",
                "minLength": 1,
                "description": "ISO 8601 date and time with UTC offset, e.g. "
                "2026-01-20T10:00:00+01:00.",
            },
        },
        "required": ["text", "due_at"],
        "additionalProperties": False,
    },
    risk=RiskLevel.SIDE_EFFECT,
)


def make(store: Store) -> Callable[..., str]:
    def set_reminder(text: str, due_at: str) -> str:
        try:
            instant = parse_instant(due_at)
        except ValueError as exc:
            raise ToolError(f"due_at: {exc}") from None
        reminder = store.add_reminder(text, instant)
        return json.dumps(reminder.model_dump(mode="json"), ensure_ascii=False)

    return set_reminder
