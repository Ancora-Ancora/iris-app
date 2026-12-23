"""The agent loop: ask, handle the calls, ask again, until an answer or a limit.

Tools are reached only through `handle_calls`, which keeps the approval gate in front of every
critical call. The loop holds no condition on what the person asked.
"""

import logging
import uuid
from datetime import datetime
from collections.abc import Callable

from iris.gates.approval import ApprovalGate
from iris.harness.budget import BudgetExhausted, RunBudget
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome, handle_calls, offered
from iris.harness.turn_controller import Stop, TurnController, limit_sentence
from iris.schemas.context import ContextBudgetExceeded, as_provider_dict
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.text import is_blank, visible_only
from iris.tools.registry import ToolRegistry

_log = logging.getLogger(__name__)


def _total(turns: list[Turn]) -> Usage:
    return Usage(
        sum(t.usage.input_tokens for t in turns), sum(t.usage.output_tokens for t in turns)
    )


_NOT_APPROVED = "The action was not performed: it was not approved."


def _progress(run_id: str, turns: list[Turn], started_at: datetime) -> AgentRun:
    return AgentRun(run_id, turns, None, None, _total(turns), started_at, None)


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
        context: ContextManager,
        *,
        controller: TurnController | None = None,
        on_turn: Callable[[Turn], None] | None = None,
        budget: RunBudget | None = None,
        model: str = "",
    ) -> None:
        """`budget` is charged with each request, at the price of `model`; it may be replaced
        between two Runs, since one that is used up never opens again."""
        self._provider = provider
        self._registry = registry
        self._gate = gate
        self._context = context
        self._controller = controller or TurnController()
        self._on_turn = on_turn
        self.budget = budget
        self._model = model

    def run(self, user_message: str) -> AgentRun:
        run_id = str(uuid.uuid4())
        started_at = self._controller.clock()
        self._context.start(user_message, at=started_at)
        turns: list[Turn] = []
        outcomes: list[Outcome] = []

        def finish(reason: StopReason, detail: str | None, text: str) -> AgentRun:
            return AgentRun(
                run_id, turns, text, reason, _total(turns), started_at,
                self._controller.clock(), detail,
            )

        while True:
            stop = self._controller.check(_progress(run_id, turns, started_at)) or self._spent()
            if stop is not None:
                text = f"{limit_sentence(stop)}\n{_happened(outcomes)}"
                return finish(stop.reason, stop.detail, text)

            try:
                response = self._request(
                    _progress(run_id, turns, started_at), offered(self._registry)
                )
            except BudgetExhausted as error:  # by who shares it, while the model was answering
                stop = Stop(StopReason.MAX_COST, str(error))
                return finish(stop.reason, stop.detail, f"{limit_sentence(stop)}\n{_happened(outcomes)}")
            except ContextBudgetExceeded as error:
                text = (
                    "I stopped before finishing: the context does not fit its budget.\n"
                    f"{_happened(outcomes)}"
                )
                return finish(StopReason.ERROR, str(error), text)
            except ProviderError as error:
                text = (
                    "I stopped before finishing: the model could not be reached.\n"
                    f"{_happened(outcomes)}"
                )
                return finish(StopReason.ERROR, one_line(str(error)), text)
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

            if not response.tool_calls:
                if response.finish_reason == "stop":
                    if is_blank(response.content):
                        text = f"The model gave no answer text. {_happened(outcomes)}"
                    else:
                        text = response.content
                    return finish(StopReason.COMPLETED, None, text)
                reason = response.finish_reason
                detail = f"the model's answer was incomplete (finish reason {reason})"
                parts = [f"I stopped before finishing: {detail}."]
                if not is_blank(response.content):
                    parts.append(visible_only(response.content))
                parts.append(_happened(outcomes))
                return finish(StopReason.ERROR, detail, "\n".join(parts))

            if any(o.status == "denied" for o in handled):
                return self._after_denial(run_id, started_at, turns, outcomes, finish)

    def _after_denial(
        self,
        run_id: str,
        started_at: datetime,
        turns: list[Turn],
        outcomes: list[Outcome],
        finish: Callable[[StopReason, str | None, str], AgentRun],
    ) -> AgentRun:
        fallback = f"{_NOT_APPROVED}\n{_happened(outcomes)}"
        stop = self._controller.check_budget(_progress(run_id, turns, started_at)) or self._spent()
        if stop is not None:
            return finish(StopReason.DENIED, None, fallback)
        try:
            response = self._request(_progress(run_id, turns, started_at), None)
        except (ProviderError, ContextBudgetExceeded, BudgetExhausted) as error:
            _log.warning("final request after a denial failed: %s", one_line(str(error)))
            return finish(StopReason.DENIED, None, fallback)
        turn = Turn(
            len(turns) + 1, list(response.tool_calls), [], response.content or None,
            response.usage, response.finish_reason,
        )
        turns.append(turn)
        self._notify(turn)
        text = fallback if is_blank(response.content) else response.content
        return finish(StopReason.DENIED, None, text)

    def _request(self, run: AgentRun, tools: list[dict] | None) -> LLMResponse:
        """One request on the context the manager builds for the Run so far."""
        self._context.offer(tools)
        messages = [as_provider_dict(m) for m in self._context.build(run)]
        # Again: the context may have asked for a summary, on the same budget.
        if self.budget is not None and (reason := self.budget.stop(self._model)) is not None:
            raise BudgetExhausted(reason)
        response = self._provider.complete(messages, tools)
        if self.budget is not None:
            self.budget.charge(response.usage, self._model)
        return response

    def _spent(self) -> Stop | None:
        reason = None if self.budget is None else self.budget.stop(self._model)
        return None if reason is None else Stop(StopReason.MAX_COST, reason)

    def _notify(self, turn: Turn) -> None:
        if self._on_turn is None:
            return
        try:
            self._on_turn(turn)
        except KeyboardInterrupt:
            raise
        except Exception:
            _log.exception("on_turn callback failed")
