"""The single tool turn: one request, the calls it asks for, one more request, the answer.

Only `handle_calls` calls `execute` on the registry it is given, which may be a wrapper that passes
the call on: the order of the checks below is what keeps a critical call from running without an
approval.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from iris.gates.approval import ApprovalGate
from iris.harness.gateway import LLMProvider
from iris.harness.problems import one_line
from iris.schemas.llm import ToolCall
from iris.schemas.text import is_blank
from iris.schemas.tools import ToolResult
from iris.tools.registry import ToolRegistry

MAX_CALLS = 8
DENIED = "DENIED"
_DENIED_TEXT = "DENIED: the person did not approve; the action was NOT performed"
_ERROR = "ERROR: "
_INCOMPLETE = ("length", "content_filter", "other")
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Outcome:
    call: ToolCall
    result: ToolResult

    @property
    def status(self) -> str:
        if self.result.error is None:
            return "done"
        return "denied" if self.result.error == DENIED else "failed"

    @property
    def message(self) -> dict[str, str]:
        result = self.result
        if result.error is None:
            content = result.content
        elif result.error == DENIED:
            content = _DENIED_TEXT
        else:
            content = f"{_ERROR}{result.error}"
        return {"role": "tool", "tool_call_id": self.call.id, "content": content}

    @classmethod
    def read(cls, call: ToolCall, content: str) -> "Outcome":
        """The outcome that `message` told with this content."""
        if content == _DENIED_TEXT:
            return cls(call, ToolResult(call.id, "", DENIED))
        if content.startswith(_ERROR):
            return cls(call, ToolResult(call.id, "", content.removeprefix(_ERROR)))
        return cls(call, ToolResult(call.id, content, None))

    @property
    def line(self) -> str:
        return f"{one_line(self.call.name)}: {self.status}"


@dataclass(frozen=True)
class TurnResult:
    answer: str
    outcomes: tuple[Outcome, ...]


def offered(registry: ToolRegistry) -> list[dict[str, Any]]:
    return [
        {"name": s.name, "description": s.description, "parameters": s.parameters}
        for s in registry.specs()
    ]


def handle_calls(
    calls: Sequence[ToolCall],
    finish_reason: str,
    registry: ToolRegistry,
    gate: ApprovalGate,
) -> tuple[Outcome, ...]:
    """Handle every call in order, one outcome each; the only place a tool is executed.

    Per call: incomplete request, too many calls, registry check, the gate, then execute.
    """
    total = len(calls)
    outcomes: list[Outcome] = []
    for position, call in enumerate(calls, start=1):
        result = _refusal(call, position, finish_reason, registry)
        if result is None:
            try:
                approved = not gate.requires_approval(call) or gate.request(call)
            except Exception:
                approved = False
            if not approved:
                result = ToolResult(call.id, "", DENIED)
            else:
                result = registry.execute(call)
                if result.error == DENIED:
                    result = ToolResult(call.id, "", f"the tool failed: {DENIED}")
        outcome = Outcome(call, result)
        outcomes.append(outcome)
        _log.info("call %d/%d: %s %s", position, total, one_line(call.name), outcome.status)
    return tuple(outcomes)


def _refusal(
    call: ToolCall, position: int, finish_reason: str, registry: ToolRegistry
) -> ToolResult | None:
    if finish_reason in _INCOMPLETE:
        message = f"not handled: the request was incomplete (finish reason {finish_reason})"
        return ToolResult(call.id, "", message)
    if position > MAX_CALLS:
        return ToolResult(call.id, "", f"not handled: at most {MAX_CALLS} calls per turn")
    return registry.check(call)


def _summary(outcomes: tuple[Outcome, ...]) -> str:
    lines = [o.line for o in outcomes]
    return "\n".join(["The model gave no answer text. What happened:", *lines])


def run_turn(
    provider: LLMProvider,
    messages: list[dict[str, Any]],
    registry: ToolRegistry,
    gate: ApprovalGate,
) -> TurnResult:
    """Ask once with the tools; if calls come back, handle them and ask once more, no tools."""
    first = provider.complete(list(messages), offered(registry))
    if not first.tool_calls:
        return TurnResult(first.content, ())
    final = handle_calls(first.tool_calls, first.finish_reason, registry, gate)
    followup = [
        *messages,
        {"role": "assistant", "content": first.content, "tool_calls": list(first.tool_calls)},
        *(o.message for o in final),
    ]
    second = provider.complete(followup, None)
    answer = _summary(final) if is_blank(second.content) else second.content
    return TurnResult(answer, final)
