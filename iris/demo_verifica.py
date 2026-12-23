"""Demo of what is measured: no key, no network, a simulated model.

    python -m iris.demo_verifica budget         # a Run that stops at a limit in money, and stays stopped
    python -m iris.demo_verifica percorso       # the right answer, by the wrong path
    python -m iris.demo_verifica completamento  # done is a declaration: three outcomes, and when a judge is asked
"""

from __future__ import annotations

import argparse
import json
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
from iris.runtime.verification import Evaluator
from iris.schemas.context import ContextPolicy
from iris.schemas.eval import EvalCase
from iris.schemas.llm import LLMResponse, Price, Usage
from iris.schemas.run import AgentRun
from iris.tools import build_registry
from iris.verification.goal import GOAL_COMPLETE, Goal
from iris.verification.verifier import RubricJudge, Verifier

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


def _path() -> None:
    print("=== the case asks to look the answer up, the model guesses it")
    case = EvalCase(
        "penale", "Che penale c'è nel contratto?", {"contains": ["3%"], "tools_used": ["recall"]}, "both"
    )
    print(f"expected: {case.expectations}")
    run = _loop(ScriptedProvider([answer("La penale è del 3%.")]), RunBudget()).run(case.input)
    print(f"answer: {run.final_message}")
    seen = Evaluator().evaluate(case, run)
    print(f"result: {'passed' if seen.result_passed else 'not passed'}")
    print(f"path: {'passed' if seen.path_passed else 'not passed'}")
    print(f"score: {seen.score:.2f}, one expectation of two")
    for note in seen.notes:
        print(f"  - {note}")


def _completion() -> None:
    done = f"Fatto. {GOAL_COMPLETE}"
    note = calls(("save_note", {"content": "Latte"}))
    rubric = {"cita": "La risposta dice che cosa ha salvato", "breve": "La risposta è di una frase"}

    def verify(title: str, goal: Goal, *steps: LLMResponse, verdicts: tuple[bool, ...] = (True, True)) -> None:
        print(f"\n=== {title}")
        run = _loop(ScriptedProvider(steps), RunBudget()).run(goal.text)
        for turn in run.turns:
            print(turn_line(turn))
        print(f"final message: {run.final_message}")
        given = [{"criterion": name, "passed": ok, "reason": "così si legge"} for name, ok in zip(rubric, verdicts)]
        judge = ScriptedProvider([answer(json.dumps({"verdicts": given}))])
        seen = Verifier(RubricJudge(judge)).verify(goal, run)
        print(f"outcome: {seen.outcome}")
        for failure in seen.failures:
            print(f"  - {failure}")
        print(f"requests to the judge: {len(judge.requests)}")

    judged = Goal("Salva una nota", rubric=rubric)
    verify("a call failed, and the model says done", judged, calls(("save_note", {"content": ""})), answer(done))
    tagged = Goal("Salva una nota", [lambda run: (False, "the note has no tag")], rubric)
    verify("a registered check fails", tagged, note, answer(done))
    verify("the work is done, but not declared", judged, note, answer("Ho salvato la nota."))
    verify("declared, and a criterion is not met", judged, note, answer(done), verdicts=(False, True))
    verify("declared, and every criterion is met", judged, note, answer(f"Ho salvato: Latte. {GOAL_COMPLETE}"))


_SCENARIOS = {"budget": _budget, "percorso": _path, "completamento": _completion}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iris.demo_verifica", description="Demo without a key: what a run may spend, and whether it did its work.")
    parser.add_argument("scenario", nargs="?", choices=tuple(_SCENARIOS), default="budget")
    args = parser.parse_args(argv)
    print("The model is simulated: no key and no network.")
    _SCENARIOS[args.scenario]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
