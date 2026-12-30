"""The Context of the evaluation cases measured on both harnesses, simulated model: no key, no network.

    python -m iris.runtime.compare_harness             # writes docs/harness-migration.md
    python -m iris.runtime.compare_harness --out FILE
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from iris.config import PROJECT_ROOT, ConfigError, Settings, load_settings
from iris.harness.folders import write_whole
from iris.harness.gateway import ProviderError
from iris.harness.now import local_now
from iris.harness.problems import one_line
from iris.harness.prompt_loader import load_system_prompt
from iris.runtime import reports
from iris.runtime.cases import CASES, CaseError, CaseFile, CaseRunner, read_cases
from iris.runtime.verification import EvalSuite, run_cases
from iris.schemas.eval import EvalCase, EvalResult
from iris.schemas.run import AgentRun

_OUT = PROJECT_ROOT / "docs" / "harness-migration.md"
_BEFORE = PROJECT_ROOT / "docs" / "harness-before.json"  # the values on the code of before deepagents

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


def _runner(files: list[CaseFile], settings: Settings, minimal: bool) -> CaseRunner:
    identity = load_system_prompt(str(settings.identity_path))
    return CaseRunner(files, identity, settings, clock=lambda: _MEASURED_AT, minimal=minimal)


def measure(files: list[CaseFile], settings: Settings, *, minimal: bool) -> Measured:
    """Run the cases as the suite does, its report included, and size every Context they build."""
    runner = _runner(files, settings, minimal)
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


# The report


def _difference(less: int, more: int) -> str:
    return f"{more - less:+d}" if more != less else "0"


def _both(less: int, more: int) -> str:
    return f"{less} and {more} ({_difference(less, more)})"


def _tokens(less: CaseMeasure, more: CaseMeasure) -> str:
    return f"{one_line(less.case_id)}: peak {_both(less.peak, more.peak)}, total {_both(less.total, more.total)}"


def _table(head: str, rows: list[str]) -> str:
    names = head.split(" | ")
    return "\n".join([f"| {head} |", f"|{'---|' * len(names)}", *(f"| {row} |" for row in rows)])


def _conclusion(pairs: list[tuple[CaseMeasure, CaseMeasure]]) -> str:
    """An advantage only when something is lower on the complete harness and nothing is higher."""
    changes = [more - less for a, b in pairs for less, more in ((a.peak, b.peak), (a.total, b.total))]
    if min(changes, default=0) < 0 and max(changes) <= 0:
        lower = [f"- {_tokens(a, b)}" for a, b in pairs if (a.peak, a.total) != (b.peak, b.total)]
        return "\n".join([
            "The complete harness builds Contexts of fewer tokens in these cases, and of more in none"
            " (minimal and complete, with the difference):", "", *lower,
        ])  # fmt: skip
    return (
        "The measure shows no advantage. The reason of the migration is what the complete harness makes available "
        "to the next steps: skills loaded when needed, files, a plan, external Tools."
    )


def _before_section(cases: tuple[CaseMeasure, ...], before: dict) -> str:
    known = [(case, before["cases"][case.case_id]) for case in cases if case.case_id in before["cases"]]
    if not known:
        return ""
    same = all((case.peak, case.total) == (then["peak"], then["total"]) for case, then in known)
    rows = [
        f"{one_line(case.case_id)} | {then['peak']} | {case.peak} | {then['total']} | {case.total}"
        for case, then in known
    ]
    # The values of before were recorded once: today's cases are compared with another day's conditions.
    values = "the same." if same else (
        "not the same. Those of before were taken at UTC, with the identity and the default settings of that"
        " commit, so a difference here is not by itself due to the harness."
    )  # fmt: skip
    return f"""## Before the migration

The values of the minimal harness at commit `{before["commit"]}`, before deepagents was there, and those of now. They are {values}

{_table("Case | Peak before | Peak now | Total before | Total now", rows)}

"""


def written(minimal: Measured, complete: Measured, before: dict | None) -> str:
    """The report in Markdown; `before` is what `docs/harness-before.json` holds, if it is there."""
    pairs = list(zip(minimal.cases, complete.cases, strict=True))
    now = local_now()
    tokens = [
        f"{one_line(a.case_id)} | {a.peak} | {b.peak} | {_difference(a.peak, b.peak)}"
        f" | {a.total} | {b.total} | {_difference(a.total, b.total)} | `{a.run_ref[:8]}`, `{b.run_ref[:8]}`"
        for a, b in pairs
    ]
    times = [f"{one_line(a.case_id)} | {a.seconds:.3f} | {b.seconds:.3f}" for a, b in pairs]
    return f"""# From the minimal harness to the complete one

Written by `python -m iris.runtime.compare_harness` on {now:%Y-%m-%d}: run it again to write it anew, do not edit it.

The minimal harness is LangChain's `create_agent`, the complete one is `create_deep_agent` of deepagents, on which IRIS runs.

Versions: {", ".join(f"{name} {number}" for name, number in reports.versions().items())}.

## What is measured

The tokens of the Context, on the cases of `evals/`: the peak is the largest Context built for a case, the total is the sum of all those built for it, earlier Conversations included. They are estimated as the budget of the Context does (`iris/harness/tokens.py`): the UTF-8 bytes divided by 3, rounded up. The model is simulated, so the values are the same at each run with the same cases, the same identity (`SOUL.md`) and the same `IRIS_*` settings.

The Runs are told a fixed date, {_MEASURED_AT:%Y-%m-%d %H:%M} UTC, and these values are taken on a computer at UTC{now:%:z}: one with another offset differs by a few tokens, on both harnesses alike.

## Tokens of the Context

{_table("Case | Peak, minimal | Peak, complete | Difference | Total, minimal | Total, complete | Difference | Runs (minimal, complete)", tokens)}

To see a Run Turn by Turn, give its identifier to `python -m iris.runtime.verification --trace <id>`, on the computer where this report was written: the Runs are in `reports/`, which is not versioned.

## Time

What one run cost on that computer, in seconds. It changes each time, and is not the quantity compared.

{_table("Case | Minimal | Complete", times)}

{_before_section(minimal.cases, before) if before else ""}## Conclusion

{_conclusion(pairs)}
"""


# The command


def _measured(files: list[CaseFile], settings: Settings) -> list[Measured] | None:
    """The minimal harness, then the complete one; None, once said why, when a case has no measure."""
    # The first Run on a harness pays for what is loaded once: it is thrown away. If it fails, the measure says so.
    for minimal in (True, False):
        EvalSuite(_runner(files, settings, minimal)).run([files[0].case])
    both: list[Measured] = []
    for minimal, name in ((True, reports.MINIMAL), (False, reports.COMPLETE)):
        both.append(measure(files, settings, minimal=minimal))
        for line in both[-1].failed:
            print(f"iris: harness {name}, case {line}", file=sys.stderr)
        if not both[-1].complete:
            raise KeyboardInterrupt
    return None if any(measured.failed for measured in both) else both


def _compare(out: Path) -> int:
    before = json.loads(_BEFORE.read_text(encoding="utf-8")) if _BEFORE.exists() else None
    both = _measured(read_cases(CASES), load_settings())
    if both is None:
        return 1
    minimal, complete = both
    print("tokens of the Context and seconds, on the minimal harness and on the complete one")
    for a, b in zip(minimal.cases, complete.cases, strict=True):
        print(f"{_tokens(a, b)}; {a.seconds:.3f} and {b.seconds:.3f} s")
    try:
        write_whole(out, written(minimal, complete, before).encode("utf-8"))
    except OSError as error:
        print(f"iris: {one_line(str(out))} cannot be written: {error.strerror}", file=sys.stderr)
        return 1
    print(f"report: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.runtime.compare_harness",
        description="Measures the tokens of the Context of each evaluation case on both harnesses. No key needed.",
    )
    parser.add_argument("--out", type=Path, default=_OUT, help="the report (default docs/harness-migration.md)")
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    try:
        return _compare(args.out)
    except (CaseError, ConfigError, ValueError, ProviderError, OSError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
    except KeyboardInterrupt:
        print("iris: interrupted, no report written", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
