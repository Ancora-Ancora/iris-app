"""read_archive: reads portions of a result kept in the context archive."""

from collections.abc import Callable

from iris.harness.context_archive import ContextArchive
from iris.schemas.tools import RiskLevel, ToolError, ToolSpec

SPEC = ToolSpec(
    name="read_archive",
    description=(
        "Reads lines of an archived result. Use it when a result was shown only in part "
        "(an archived result with a reference such as arc-1). Lines count from 0. "
        "Read only the portion you need."
    ),
    parameters={
        "type": "object",
        "properties": {
            "ref": {"type": "string", "minLength": 1, "description": "The archive reference."},
            "offset": {
                "type": "integer", "minimum": 0, "default": 0,
                "description": "First line to read, counting from 0.",
            },
            "limit": {
                "type": "integer", "minimum": 1, "default": 200,
                "description": "Most lines to read.",
            },
        },
        "required": ["ref"],
        "additionalProperties": False,
    },
    risk=RiskLevel.READ_ONLY,
)


def make(archive: ContextArchive) -> Callable[..., str]:
    def read_archive(ref: str, offset: int = 0, limit: int = 200) -> str:
        try:
            return archive.read(ref, int(offset), int(limit))  # 3.0 passes the schema
        except KeyError:
            raise ToolError(f"unknown archive reference {ref}") from None

    return read_archive
