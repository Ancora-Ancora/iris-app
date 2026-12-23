"""Demo of what is measured: no key, no network, a simulated model.

    python -m iris.demo_verifica budget    # a Run that stops at a limit in money, and stays stopped
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal

from iris.effects import turn_line
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.budget import BudgetExhausted, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.mock_backend.store import Store
from iris.runtime.telemetry import money
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Price, Usage
from iris.schemas.run import AgentRun
from iris.tools import build_registry

_MODEL = "simulated"
_PRICE = Price(Decimal("0.10"), Decimal("0.40"))
_USAGE = Usage(1000, 100)


def _loop(provider: LLMProvider, budget: RunBudget) -> AgentLoop:
    archive = ContextArchive()
    registry = build_registry(Store(), archive)
    context = ContextManager("You are IRIS.", ContextPolicy(), archive, risk=registry.risk)
    gate = ApprovalGate(registry, deny_all)
    return AgentLoop(provider, registry, gate, context, budget=budget, model=_MODEL)


def _show(run: AgentRun) -> None:
    for turn in run.turns:
        print(turn_line(turn))
    print(f"stop: {run.stop_reason.value} ({run.stop_detail})")


def _budget() -> None:
    limit = Decimal("0.0002")
    print(f"=== a limit of ${limit}, a model that always asks for a search")
    print(f"price: ${_PRICE.input} per million input tokens, ${_PRICE.output} output; each request: 1000+100 tokens")
    search = calls(("search_web", {"query": "ricette"}))
    asking = LLMResponse(search.content, search.tool_calls, _USAGE, search.finish_reason)
    budget = RunBudget(max_cost=limit, prices={_MODEL: _PRICE})
    _show(_loop(ScriptedProvider([asking]), budget).run("Continua a cercare"))
    print("by hand: 2 x (1000 x 0.10 + 100 x 0.40) / 1000000 = 0.00028")
    before = budget.snapshot()
    print(f"budget: {before.tokens_used} tokens, ${money(before.cost_used)}, used up: {before.exhausted}")

    print("\n=== another component charges the same budget")
    try:
        budget.charge(_USAGE, _MODEL)
    except BudgetExhausted as error:
        print(f"BudgetExhausted: {error}")
    print(f"unchanged: {budget.snapshot() == before}")

    print("\n=== a model without a price")
    free = RunBudget()
    _loop(ScriptedProvider([answer("Ciao.")]), free).run("Ciao")
    print(f"no limit in money: cost {free.snapshot().cost_used}, not zero")
    unasked = ScriptedProvider([answer("Ciao.")])
    _show(_loop(unasked, RunBudget(max_cost=limit)).run("Ciao"))
    print(f"with the limit: {len(unasked.requests)} requests sent")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iris.demo_verifica", description="Demo without a key: what a run may spend.")
    parser.add_argument("scenario", nargs="?", choices=("budget",), default="budget")
    parser.parse_args(argv)
    print("The model is simulated: no key and no network.")
    _budget()
    return 0


if __name__ == "__main__":
    sys.exit(main())
