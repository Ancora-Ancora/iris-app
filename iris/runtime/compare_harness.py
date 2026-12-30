"""The measure of the Context of the evaluation cases, with the simulated model: no key, no network.

    python -m iris.runtime.compare_harness
"""

from __future__ import annotations

import argparse
import io
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from iris.config import ConfigError, Settings, load_settings
from iris.harness.gateway import ProviderError
from iris.harness.problems import one_line
from iris.harness.prompt_loader import load_system_prompt
from iris.runtime import reports
from iris.runtime.cases import CASES, CaseError, CaseFile, CaseRunner, read_cases
from iris.runtime.verification import run_cases
from iris.schemas.eval import EvalCase, EvalResult
from iris.schemas.run import AgentRun

# The date in the Context names the weekday, which is longer on some days than on others: every
# measure is told the same instant, so that two of them can be compared.
_MEASURED_AT = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)


@dataclass(frozen=True)
class CaseMeasure:
    case_id: str
    peak: int  # the largest Context
    total: int  # the sum of all those built
    seconds: float  # of its Runs, earlier Conversations included
    run_ref: str


@dataclass(frozen=True)
class Measured:
    report: Path  # of the suite, for --trace
    cases: tuple[CaseMeasure, ...]  # those that passed
    failed: tuple[str, ...]  # one line for each case that did not, with its notes
    complete: bool


def measure(files: list[CaseFile], settings: Settings) -> Measured:
    """Run the cases as the suite does, its report included, and size every Context they build."""
    identity = load_system_prompt(str(settings.identity_path))
    runner = CaseRunner(files, identity, settings, clock=lambda: _MEASURED_AT)
    cases: list[CaseMeasure] = []
    failed: list[str] = []

    def on_case(case: EvalCase, result: EvalResult, run: AgentRun | None) -> None:
        if not result.passed or run is None:
            failed.append(one_line(f"{case.id}: {'; '.join(result.notes)}"))
            return
        sizes = runner.contexts(case)
        cases.append(CaseMeasure(case.id, max(sizes), sum(sizes), runner.seconds(case), run.run_id))

    report, path = run_cases(files, runner, reports.SIMULATED, on_case)
    return Measured(path, tuple(cases), tuple(failed), report.complete)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.runtime.compare_harness",
        description="Measures the tokens of the Context of each evaluation case. No key needed.",
    )
    parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    try:
        measured = measure(read_cases(CASES), load_settings())
    except (CaseError, ConfigError, FileNotFoundError, ValueError, ProviderError, OSError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    for case in measured.cases:
        print(
            f"{one_line(case.case_id)}: peak {case.peak}, total {case.total} tokens; "
            f"{case.seconds:.3f} s, run {case.run_ref[:8]}"
        )
    for line in measured.failed:
        print(f"FAILED  {line}")
    print(f"report: {measured.report}")
    if not measured.complete:
        print("iris: interrupted, the cases left were not run", file=sys.stderr)
    return 0 if measured.complete and not measured.failed else 1


if __name__ == "__main__":
    sys.exit(main())
