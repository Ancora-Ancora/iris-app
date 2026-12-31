"""The record of one agent Run: its Turns, usage and why it stopped."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from iris.schemas.llm import ToolCall, Usage
from iris.schemas.tools import ToolResult


class StopReason(StrEnum):
    COMPLETED = "completed"
    MAX_TURNS = "max_turns"
    MAX_TIME = "max_time"
    MAX_COST = "max_cost"
    ERROR = "error"
    DENIED = "denied"


@dataclass(frozen=True)
class Turn:
    index: int
    proposed_calls: list[ToolCall]
    results: list[ToolResult]
    message: str | None
    usage: Usage = Usage(0, 0)
    finish_reason: str = "stop"


@dataclass(frozen=True)
class AgentRun:
    run_id: str
    turns: list[Turn]
    final_message: str | None  # None only while the Run is in progress
    stop_reason: StopReason | None  # None only while the Run is in progress
    usage: Usage
    started_at: datetime
    ended_at: datetime | None  # None only while the Run is in progress
    stop_detail: str | None = None


def _usage_dict(usage: Usage) -> dict:
    return {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}


def _result_dict(result: ToolResult) -> dict:
    data = {"call_id": result.call_id, "content": result.content, "error": result.error}
    # Only when true: the records without an Approval stay as they were.
    return data | {"approved": True} if result.approved else data


def run_as_dict(run: AgentRun) -> dict:
    """The Run as JSON-ready plain data."""
    return {
        "run_id": run.run_id,
        "turns": [
            {
                "index": t.index,
                "proposed_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments}
                    for c in t.proposed_calls
                ],
                "results": [_result_dict(r) for r in t.results],
                "message": t.message,
                "usage": _usage_dict(t.usage),
                "finish_reason": t.finish_reason,
            }
            for t in run.turns
        ],
        "final_message": run.final_message,
        "stop_reason": run.stop_reason.value if run.stop_reason is not None else None,
        "stop_detail": run.stop_detail,
        "usage": _usage_dict(run.usage),
        "started_at": run.started_at.isoformat(),
        "ended_at": run.ended_at.isoformat() if run.ended_at is not None else None,
    }
