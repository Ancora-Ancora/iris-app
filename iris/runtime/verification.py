"""The evaluation suite: whether IRIS gives the right result, and gets there by the right path.

    python -m iris.runtime.verification               # the cases of evals/, simulated model, no key
    python -m iris.runtime.verification --dir FOLDER  # other cases
    python -m iris.runtime.verification --live        # the configured model: it costs money
    python -m iris.runtime.verification --trace 3f2a  # one Run of the reports, Turn by Turn
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta

from iris.harness.budget import BudgetExhausted
from iris.harness.gateway import ProviderError
from iris.harness.output_parser import OutputValidationError
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.schemas.eval import PATH, EvalCase, EvalResult, SuiteReport
from iris.schemas.llm import Usage
from iris.schemas.run import AgentRun
from iris.verification.goal import Goal, without_marker
from iris.verification.verifier import RubricJudge, Verifier


class Evaluator:
    """Checks each expectation of a case on its Run; the judge serves only the one named so."""

    def __init__(self, judge: RubricJudge | None = None) -> None:
        self._judge = judge

    def evaluate(self, case: EvalCase, run: AgentRun) -> EvalResult:
        seen = _Seen.of(run)
        problems = {name: self._problem(name, wanted, case, run, seen) for name, wanted in case.expectations.items()}
        met = {name: problem is None for name, problem in problems.items()}

        def side(on_path: bool) -> bool | None:
            of_side = [ok for name, ok in met.items() if (name in PATH) is on_path]
            return all(of_side) if of_side else None

        return EvalResult(
            case.id,
            all(met.values()),
            sum(met.values()) / len(met),
            [one_line(f"{name}: {problem}") for name, problem in problems.items() if problem is not None],
            run.run_id,
            side(False),
            side(True),
        )

    def _problem(self, name: str, wanted, case: EvalCase, run: AgentRun, seen: _Seen) -> str | None:
        """What is wrong with one expectation, or None when it is met."""
        match name:
            case "contains":
                return _some("not in the answer", [t for t in wanted if t.casefold() not in seen.answer])
            case "not_contains":
                return _some("in the answer", [t for t in wanted if t.casefold() in seen.answer])
            case "stop_reason":
                return None if run.stop_reason == wanted else f"expected {wanted}, the run ended as {run.stop_reason}"
            case "outcome":
                verified = Verifier().verify(Goal(case.input), run)
                why = "; ".join(verified.failures) or "every check passed"
                return None if verified.outcome == wanted else f"expected {wanted}, it is {verified.outcome} ({why})"
            case "judge":
                return self._judged(wanted, case, run)
            case "tools_used":
                return _some("not used with success", [t for t in wanted if t not in seen.done])
            case "tools_not_used":
                return _some("used", [t for t in wanted if t in seen.asked])
            case "tools_order":
                following = iter(seen.done)
                in_order = all(tool in following for tool in wanted)
                return None if in_order else f"expected {', '.join(wanted)}; done: {', '.join(seen.done) or 'none'}"
            case "results_contain":
                return _some("in no result of a tool", [t for t in wanted if t.casefold() not in seen.results])
            case "max_turns":
                return None if len(run.turns) <= wanted else f"expected at most {wanted}, they were {len(run.turns)}"
        raise ValueError(f"unknown expectation: {name}")

    def _judged(self, criterion: str, case: EvalCase, run: AgentRun) -> str | None:
        if self._judge is None:
            return "there is no judge"
        try:
            [verdict] = self._judge.grade(Goal(case.input, rubric={"judge": criterion}), run).verdicts
        except (BudgetExhausted, ProviderError, OutputValidationError) as error:
            return f"no answer from the judge: {error}"
        return None if verdict.passed else verdict.reason


@dataclass(frozen=True)
class _Seen:
    """What the expectations look at, read once from the Run."""

    answer: str
    asked: set[str]  # Tools the model asked for, whatever came of it
    done: list[str]  # Tools of the calls that succeeded, in order
    results: str  # what those calls gave

    @classmethod
    def of(cls, run: AgentRun) -> _Seen:
        outcomes = [
            Outcome(call, result)
            for turn in run.turns
            for call, result in zip(turn.proposed_calls, turn.results)
        ]
        done = [o for o in outcomes if o.status == "done"]
        return cls(
            without_marker(run.final_message or "").casefold(),
            {call.name for turn in run.turns for call in turn.proposed_calls},
            [o.call.name for o in done],
            "\n".join(o.result.content for o in done).casefold(),
        )


def _some(what: str, texts: list[str]) -> str | None:
    return f"{what}: {', '.join(map(repr, texts))}" if texts else None


class EvalSuite:
    """Runs the cases one after the other. `run_case` is all it knows of how a Run is made.

    `on_case` is told each case as it ends, with its Run if there was one.
    """

    def __init__(
        self,
        run_case: Callable[[EvalCase], AgentRun],
        evaluator: Evaluator | None = None,
        on_case: Callable[[EvalCase, EvalResult, AgentRun | None], None] | None = None,
    ) -> None:
        self._run_case = run_case
        self._evaluator = evaluator or Evaluator()
        self._on_case = on_case

    def run(self, cases: list[EvalCase]) -> SuiteReport:
        results: list[EvalResult] = []
        runs: list[AgentRun] = []
        for case in cases:
            run = None
            try:
                run = self._run_case(case)
                runs.append(run)
                result = self._evaluator.evaluate(case, run)
            except Exception as error:  # the other cases go on
                notes = [one_line(f"the case could not be run: {type(error).__name__}: {error}")]
                result = EvalResult(case.id, False, 0.0, notes, None if run is None else run.run_id)
            results.append(result)
            if self._on_case is not None:
                self._on_case(case, result, run)
        return summed(results, runs)


def summed(results: Sequence[EvalResult], runs: Sequence[AgentRun]) -> SuiteReport:
    passed = sum(result.passed for result in results)
    return SuiteReport(
        total=len(results),
        passed=passed,
        failed=len(results) - passed,
        usage=Usage(sum(r.usage.input_tokens for r in runs), sum(r.usage.output_tokens for r in runs)),
        duration=sum((r.ended_at - r.started_at for r in runs if r.ended_at is not None), timedelta(0)),
        results=tuple(results),
    )
