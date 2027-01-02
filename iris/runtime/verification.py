"""The evaluation suite: whether IRIS gives the right result, and gets there by the right path.

    python -m iris.runtime.verification               # the cases of evals/, simulated model, no key
    python -m iris.runtime.verification --dir FOLDER  # other cases
    python -m iris.runtime.verification --live        # the configured model: it costs money
    python -m iris.runtime.verification --minimal     # the minimal harness instead of the complete one
    python -m iris.runtime.verification --trace 3f2a  # one Run of the reports, Turn by Turn
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from iris.config import ConfigError, Settings, load_settings
from iris.harness.budget import BudgetExhausted
from iris.harness.gateway import LLMProvider, ProviderError, create_provider
from iris.harness.now import local_now
from iris.harness.output_parser import OutputValidationError
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.modes import open_mode
from iris.rag.citations import check, found_segments
from iris.runtime import reports
from iris.runtime.cases import CASES, CaseError, CaseFile, CaseRunner, read_cases
from iris.runtime.telemetry import recorded, trace_lines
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
                return _some("not in the answer", [t for t in wanted if t.casefold() not in seen.answer.casefold()])
            case "not_contains":
                return _some("in the answer", [t for t in wanted if t.casefold() in seen.answer.casefold()])
            case "cites":
                cited = {c.citation.source_ref for c in check(seen.answer, found_segments([run])) if c.citation}
                return _some("without a citation that holds", [t for t in wanted if t not in cited])
            case "dated":
                given = {t: day for t, day in wanted.items() if t.casefold() in seen.answer.casefold()}
                return _some("given without its date", [t for t, day in given.items() if day.casefold() not in seen.answer.casefold()])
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
            case "first_tool":
                return None if seen.first == wanted else f"expected {wanted} first; first called: {seen.first or 'none'}"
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
    first: str | None  # the Tool of the first call asked for

    @classmethod
    def of(cls, run: AgentRun) -> _Seen:
        outcomes = [
            Outcome(call, result)
            for turn in run.turns
            for call, result in zip(turn.proposed_calls, turn.results)
        ]
        done = [o for o in outcomes if o.status == "done"]
        proposed = [call.name for turn in run.turns for call in turn.proposed_calls]
        return cls(
            without_marker(run.final_message or ""),
            set(proposed),
            [o.call.name for o in done],
            "\n".join(o.result.content for o in done).casefold(),
            next(iter(proposed), None),
        )


def _some(what: str, texts: list[str]) -> str | None:
    return f"{what}: {', '.join(map(repr, texts))}" if texts else None


class CaseEvaluator(Evaluator):
    """For the cases of a `CaseRunner`: each is judged by its own judge, on the budget of its Run."""

    def __init__(self, runner: CaseRunner) -> None:
        super().__init__()
        self._runner = runner

    def evaluate(self, case: EvalCase, run: AgentRun) -> EvalResult:
        return Evaluator(self._runner.judge(case)).evaluate(case, run)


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
                result = _broken(case, run, f"the case could not be run: {type(error).__name__}: {error}")
            except KeyboardInterrupt:  # what was paid for stays: the Run is there, its judgement is not
                if run is not None and self._on_case is not None:
                    self._on_case(case, _broken(case, run, "interrupted before its evaluation ended"), run)
                raise
            results.append(result)
            if self._on_case is not None:
                self._on_case(case, result, run)
        return summed(results, runs)


def _broken(case: EvalCase, run: AgentRun | None, why: str) -> EvalResult:
    return EvalResult(case.id, False, 0.0, [one_line(why)], None if run is None else run.run_id)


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


# The command


def _say(*lines: str) -> None:
    """Print at once; when nobody reads any more, e.g. `| head -1`, the suite goes on to its report."""
    try:
        print("\n".join(lines), flush=True)
    except BrokenPipeError:
        nowhere = open(os.devnull, "w", encoding="utf-8")
        try:
            os.dup2(nowhere.fileno(), sys.stdout.fileno())  # or the flush at exit fails too
        except (OSError, ValueError):
            pass
        sys.stdout = nowhere


def _verdict(passed: bool | None) -> str:
    return "not asked" if passed is None else "passed" if passed else "not passed"


def _case_lines(result: EvalResult, run: AgentRun | None) -> list[str]:
    made = "no run"
    if run is not None:
        used = run.usage.input_tokens + run.usage.output_tokens
        made = f"{len(run.turns)} turns, {used} tokens, run {run.run_id[:8]}"
    if result.passed:
        return [f"passed  {one_line(result.case_id)} ({made})"]
    sides = f"result: {_verdict(result.result_passed)}, path: {_verdict(result.path_passed)}"
    return [
        f"FAILED  {one_line(result.case_id)} ({made}), score {result.score:.2f}, {sides}",
        *(f"        - {note}" for note in result.notes),
    ]


def run_cases(
    files: list[CaseFile],
    runner: CaseRunner,
    model: str,
    on_case: Callable[[EvalCase, EvalResult, AgentRun | None], None],
) -> tuple[reports.Report, Path]:
    """Run the cases and write the report, also of a suite cut short by Ctrl-C (`complete` False)."""
    sources = {file.case.id: file.source for file in files}
    attempts: list[reports.Attempt] = []

    def kept(case: EvalCase, result: EvalResult, run: AgentRun | None) -> None:
        attempts.append(reports.Attempt(case=sources[case.id], result=result, run=run))
        on_case(case, result, run)

    complete = False
    try:
        EvalSuite(runner, CaseEvaluator(runner), kept).run([file.case for file in files])
        complete = True
    except KeyboardInterrupt:
        pass
    done = summed([a.result for a in attempts], [a.run for a in attempts if a.run is not None])
    usage = done.usage
    report = reports.Report(
        at=local_now(),
        model=model,
        versions=reports.versions(),
        harness=runner.harness,
        mode=runner.mode,
        complete=complete,
        total=done.total,
        passed=done.passed,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        other_tokens=max(0, runner.spent() - usage.input_tokens - usage.output_tokens),
        seconds=done.duration.total_seconds(),
        attempts=tuple(attempts),
    )
    return report, reports.write(report, reports.REPORTS)


def _suite(files: list[CaseFile], settings: Settings, provider: LLMProvider | None, minimal: bool) -> int:
    model = reports.SIMULATED if provider is None else settings.model
    runner = CaseRunner(files, open_mode(settings), settings, provider, minimal=minimal)
    _say(f"model {one_line(model)}, harness {runner.harness}, mode {runner.mode}, {len(files)} cases")
    report, path = run_cases(files, runner, model, lambda case, result, run: _say(*_case_lines(result, run)))
    if not report.complete:
        print("iris: interrupted, the cases left were not run", file=sys.stderr)
    other = report.other_tokens
    more = f" (and {other} for earlier conversations, summaries and the judge)" if other else ""
    _say(
        f"\n{report.passed} of {report.total} cases passed; tokens: {report.input_tokens} input, "
        f"{report.output_tokens} output{more}; duration: {report.seconds:.0f} s",
        f"report: {path}",
    )
    return 0 if report.complete and report.passed == report.total else 1


def _trace(start: str) -> int:
    found = {
        attempt.run.run_id: (report, attempt)
        for _, report in reports.latest(reports.REPORTS)
        for attempt in report.attempts
        if attempt.run is not None and start and attempt.run.run_id.startswith(start)
    }
    if len(found) != 1:
        print(f"iris: {'more than one' if found else 'no'} run begins with {one_line(start)}", file=sys.stderr)
        return 1
    [(report, attempt)] = found.values()
    print("\n".join(trace_lines(recorded(attempt.run, attempt.case.get("input"), report.model), attempt.run)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.runtime.verification", description="Runs the evaluation cases. No key needed, but for --live."
    )
    parser.add_argument("--dir", type=Path, default=CASES, help="folder of the cases (default evals/)")
    parser.add_argument("--live", action="store_true", help="ask the configured model: it costs money")
    parser.add_argument("--minimal", action="store_true", help="the minimal harness instead of the complete one")
    parser.add_argument("--trace", metavar="RUN", help="the start of the identifier of a run of the reports")
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    if args.trace is not None:
        return _trace(args.trace)
    try:
        files = read_cases(args.dir)
        settings = load_settings()
        return _suite(files, settings, create_provider(settings) if args.live else None, args.minimal)
    except (CaseError, ConfigError, FileNotFoundError, ValueError, ProviderError, OSError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
