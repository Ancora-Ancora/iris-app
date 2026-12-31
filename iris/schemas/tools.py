"""What a tool is and what a call to it produces."""

from dataclasses import dataclass
from enum import Enum


class RiskLevel(Enum):
    READ_ONLY = "read_only"
    SIDE_EFFECT = "side_effect"
    CRITICAL = "critical"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema of the arguments
    risk: RiskLevel


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    error: str | None = None
    approved: bool = False  # a person said yes to this call before it ran (ADR-0024)


class ToolError(ValueError):
    """A tool's report of one or more problems; each problem is one sentence."""

    def __init__(self, *problems: str) -> None:
        super().__init__("; ".join(problems))
        self.problems = tuple(problems)
