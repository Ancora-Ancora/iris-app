"""The agent loop: ask, handle the calls, ask again, until an answer or a limit.

Tools are reached only through `handle_calls`, which keeps the approval gate in front of every
critical call. The loop holds no condition on what the person asked.
"""

import logging
import uuid
from collections.abc import Callable
from typing import Any

from iris.gates.approval import ApprovalGate
from iris.harness.gateway import LLMProvider
from iris.harness.tool_turn import Outcome, handle_calls, offered
from iris.harness.turn_controller import TurnController, limit_sentence
from iris.schemas.llm import Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.text import is_blank
from iris.tools.registry import ToolRegistry

_log = logging.getLogger(__name__)


def _total(turns: list[Turn]) -> Usage:
    return Usage(
        sum(t.usage.input_tokens for t in turns), sum(t.usage.output_tokens for t in turns)
    )


def _happened(outcomes: list[Outcome]) -> str:
    return "\n".join(["What happened:", *(o.line for o in outcomes)]) if outcomes else (
        "What happened:\nNo action was taken."
    )


class AgentLoop:
    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        gate: ApprovalGate,
        system: str,
        *,
        controller: TurnController | None = None,
        on_turn: Callable[[Turn], None] | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._gate = gate
        self._system = system
        self._controller = controller or TurnController()
        self._on_turn = on_turn

    def run(self, user_message: str) -> AgentRun:
        run_id = str(uuid.uuid4())
        started_at = self._controller.clock()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system},
            {"role": "user", "content": user_message},
        ]
        turns: list[Turn] = []
        outcomes: list[Outcome] = []

        def finish(reason: StopReason, detail: str | None, text: str) -> AgentRun:
            return AgentRun(
                run_id, turns, text, reason, _total(turns), started_at,
                self._controller.clock(), detail,
            )

        while True:
            progress = AgentRun(
                run_id, turns, None, None, _total(turns), started_at, None
            )
            stop = self._controller.check(progress)
            if stop is not None:
                text = f"{limit_sentence(stop)}\n{_happened(outcomes)}"
                return finish(stop.reason, stop.detail, text)

            response = self._provider.complete(messages, offered(self._registry))
            handled = handle_calls(
                response.tool_calls, response.finish_reason, self._registry, self._gate
            )
            outcomes.extend(handled)
            turn = Turn(
                len(turns) + 1,
                list(response.tool_calls),
                [o.result for o in handled],
                response.content or None,
                response.usage,
                response.finish_reason,
            )
            turns.append(turn)
            self._notify(turn)

            if not response.tool_calls and response.finish_reason == "stop":
                if is_blank(response.content):
                    text = f"The model gave no answer text. {_happened(outcomes)}"
                else:
                    text = response.content
                return finish(StopReason.COMPLETED, None, text)

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": list(response.tool_calls),
                }
            )
            messages.extend(o.message for o in handled)

    def _notify(self, turn: Turn) -> None:
        if self._on_turn is None:
            return
        try:
            self._on_turn(turn)
        except KeyboardInterrupt:
            raise
        except Exception:
            _log.exception("on_turn callback failed")
