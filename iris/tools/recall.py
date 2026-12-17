"""recall: a declared placeholder until IRIS has a memory."""

from collections.abc import Callable

from iris.mock_backend.store import Store
from iris.schemas.tools import RiskLevel, ToolSpec

SPEC = ToolSpec(
    name="recall",
    description=(
        "Looks up what IRIS remembers about a topic. IRIS has no memory yet, so this always "
        "returns nothing: do not rely on it."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "What to remember."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    risk=RiskLevel.READ_ONLY,
)


def make(store: Store) -> Callable[..., str]:
    def recall(query: str) -> str:
        return "[]"

    return recall
