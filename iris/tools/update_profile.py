"""update_profile: keeps what is always true of the person."""

import json
from collections.abc import Callable
from typing import Any

from iris.harness.memory import MAX_LENGTH, MemoryStore
from iris.schemas.tools import RiskLevel, ToolSpec


def _pairs(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": {"type": "string", "minLength": 1, "maxLength": MAX_LENGTH},
        "description": description,
    }


SPEC = ToolSpec(
    name="update_profile",
    description=(
        "Adds to the person's profile what is always true of them, or replaces it when it changed: where "
        "they live, diet, allergies, people close to them, lasting preferences. Use it as soon as they "
        "say so, also in passing. Give only what is new: the rest stays. Reuse the names already in the "
        "profile. Give at least one of the three. Single events go to remember."
    ),
    parameters={
        "type": "object",
        "properties": {
            "preferences": _pairs("Name and value, such as city and Valencia, in the person's language."),
            "known_people": _pairs("Name of the person and who they are, in the person's language."),
            "stable_facts": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": MAX_LENGTH},
                "description": "Short sentences that fit neither of the others.",
            },
        },
        "additionalProperties": False,
    },
    risk=RiskLevel.SIDE_EFFECT,
)


def make(memory: MemoryStore) -> Callable[..., str]:
    def update_profile(**patch: Any) -> str:
        memory.update_profile(memory.user_id, patch)
        return json.dumps({"updated": patch}, ensure_ascii=False)

    return update_profile
