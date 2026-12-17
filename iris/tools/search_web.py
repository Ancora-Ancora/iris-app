"""search_web: a search over a small fixed set of fictitious pages."""

import json
from collections.abc import Callable

from iris.mock_backend.search import search
from iris.mock_backend.store import Store
from iris.schemas.tools import RiskLevel, ToolSpec

SPEC = ToolSpec(
    name="search_web",
    description=(
        "Searches the web. It searches a small simulated index, not the real web: its results "
        "are not real and must be presented as simulated."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "The words to search."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    risk=RiskLevel.READ_ONLY,
)


def make(store: Store) -> Callable[..., str]:
    def search_web(query: str) -> str:
        found = {"simulated": True, "results": search(query)}
        return json.dumps(found, ensure_ascii=False)

    return search_web
