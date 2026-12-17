"""The single tool turn: one request, the calls it asks for, one more request, the answer.

This module is the only caller of `registry.execute`: the order of the checks below is what
keeps a critical call from running without an approval.
"""

import logging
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


@dataclass(frozen=True)
class TurnResult:
    answer: str
    outcomes: tuple[Outcome, ...]


def _offered(registry: ToolRegistry) -> list[dict[str, Any]]:
    return [
        {"name": s.name, "description": s.description, "parameters": s.parameters}
        for s in registry.specs()
    ]


def _handle(
    call: ToolCall,
    position: int,
    finish_reason: str,
    registry: ToolRegistry,
    gate: ApprovalGate,
) -> ToolResult:
    if position > MAX_CALLS:
        return ToolResult(call.id, "", f"not handled: at most {MAX_CALLS} calls per turn")
    if finish_reason in _INCOMPLETE:
        message = f"not handled: the request was incomplete (finish reason {finish_reason})"
        return ToolResult(call.id, "", message)
    refused = registry.check(call)
    if refused is not None:
        return refused
    try:
        approved = not gate.requires_approval(call) or gate.request(call)
    except Exception:
        approved = False
    if not approved:
        return ToolResult(call.id, "", DENIED)
    result = registry.execute(call)
    if result.error == DENIED:
        return ToolResult(call.id, "", f"the tool failed: {DENIED}")
    return result


def _tool_message(outcome: Outcome) -> dict[str, str]:
    result = outcome.result
    if result.error is None:
        content = result.content
    elif result.error == DENIED:
        content = _DENIED_TEXT
    else:
        content = f"ERROR: {result.error}"
    return {"role": "tool", "tool_call_id": outcome.call.id, "content": content}


def _summary(outcomes: tuple[Outcome, ...]) -> str:
    lines = [f"{one_line(o.call.name)}: {o.status}" for o in outcomes]
    return "\n".join(["The model gave no answer text. What happened:", *lines])


def run_turn(
    provider: LLMProvider,
    messages: list[dict[str, Any]],
    registry: ToolRegistry,
    gate: ApprovalGate,
) -> TurnResult:
    """Ask once with the tools; if calls come back, handle them and ask once more, no tools."""
    first = provider.complete(list(messages), _offered(registry))
    if not first.tool_calls:
        return TurnResult(first.content, ())
    total = len(first.tool_calls)
    outcomes: list[Outcome] = []
    for position, call in enumerate(first.tool_calls, start=1):
        result = _handle(call, position, first.finish_reason, registry, gate)
        outcome = Outcome(call, result)
        outcomes.append(outcome)
        _log.info("call %d/%d: %s %s", position, total, one_line(call.name), outcome.status)
    followup = [
        *messages,
        {"role": "assistant", "content": first.content, "tool_calls": list(first.tool_calls)},
        *(_tool_message(o) for o in outcomes),
    ]
    second = provider.complete(followup, None)
    final = tuple(outcomes)
    answer = _summary(final) if is_blank(second.content) else second.content
    return TurnResult(answer, final)
