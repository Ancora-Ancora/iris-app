"""The Runs of an Owner in the local file: measures of a period, and the Trace of each one.

    python -m iris.runtime.telemetry              # the last 7 days and the latest Runs
    python -m iris.runtime.telemetry --days 30
    python -m iris.runtime.telemetry 3f2a9c1e     # one Run Turn by Turn, by the start of its identifier
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import cache
from statistics import fmean, median

from pydantic import TypeAdapter

from iris.config import DEFAULT_OWNER, ConfigError, load_settings
from iris.harness.database import Database, DatabaseError
from iris.harness.now import local_now
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.schemas.run import AgentRun, StopReason, run_as_dict
from iris.schemas.text import visible_only, writable

_COLUMNS = "run_id, ended_at, stop_reason, input_tokens, output_tokens, seconds, turns, model, cost, request"
_LISTED = 20
_SHOWN = 200  # characters of a request in the list
_TOLD = re.compile(r'; read it with read_document, path ".*"\]$', re.M)  # written by `Files.content`


@dataclass(frozen=True)
class RecordedRun:
    """One line of the list of Runs; None is what was not told when it was recorded."""

    run_id: str
    ended_at: datetime
    stop_reason: StopReason
    input_tokens: int
    output_tokens: int
    seconds: float
    turns: int
    model: str | None
    cost: Decimal | None
    request: str | None


def recorded(run: AgentRun, request: str | None = None, model: str | None = None) -> RecordedRun:
    """The line of a finished Run kept elsewhere, whose cost is not known."""
    return RecordedRun(
        run.run_id,
        run.ended_at,
        run.stop_reason,
        run.usage.input_tokens,
        run.usage.output_tokens,
        (run.ended_at - run.started_at).total_seconds(),
        len(run.turns),
        model,
        None,
        request,
    )


class Telemetry:
    """The recorded Runs of one Owner; every window closes at the instant of `clock`."""

    def __init__(
        self, db: Database, user_id: str = DEFAULT_OWNER, clock: Callable[[], datetime] = local_now
    ) -> None:
        self._db = db
        self._user_id = user_id
        self._clock = clock

    def record(
        self, run: AgentRun, *, request: str | None = None, model: str | None = None, cost: Decimal | None = None
    ) -> None:
        """Keep a finished Run with its Trace; the same Run again replaces the one before."""
        if run.ended_at is None or run.stop_reason is None:
            raise ValueError("only a finished run can be recorded")
        row = (
            self._user_id,
            run.run_id,
            _instant(run.ended_at),
            run.stop_reason.value,
            run.usage.input_tokens,
            run.usage.output_tokens,
            (run.ended_at - run.started_at).total_seconds(),
            len(run.turns),
            None if model is None else writable(model),
            None if cost is None else money(cost),
            None if request is None else writable(request),
            writable(json.dumps(run_as_dict(run), ensure_ascii=False)),
        )
        with self._db.transaction() as sql:
            sql.execute(
                f"INSERT OR REPLACE INTO runs (user_id, {_COLUMNS}, trace) VALUES ({', '.join('?' * len(row))})", row
            )

    def summary(self, window: timedelta) -> dict:
        """The Runs ended in the window; durations are in seconds, None with no Run."""
        now = self._clock()
        runs = self._read("AND ended_at > ? AND ended_at <= ?", _instant(now - window), _instant(now))
        seconds = [run.seconds for run in runs]
        return {
            "runs": len(runs),
            "input_tokens": sum(run.input_tokens for run in runs),
            "output_tokens": sum(run.output_tokens for run in runs),
            "duration_p50": median(seconds) if runs else None,
            "duration_max": max(seconds, default=None),
            "turns_mean": fmean(run.turns for run in runs) if runs else None,
            "stop_reason": dict(Counter(run.stop_reason.value for run in runs)),
            "cost": sum((run.cost for run in runs if run.cost is not None), Decimal(0)),
            "runs_without_cost": sum(run.cost is None for run in runs),
        }

    def latest(self, limit: int = 50) -> list[RecordedRun]:
        """The last ended first."""
        return self._read("ORDER BY ended_at DESC, rowid DESC LIMIT ?", limit)

    def trace(self, run_id: str) -> tuple[RecordedRun, AgentRun]:
        """The Run whose identifier begins so; `LookupError` when it is not one."""
        where = "AND substr(run_id, 1, ?) = ? LIMIT 2"
        found = self._read(where, len(run_id), run_id) if run_id else []
        if len(found) != 1:
            raise LookupError("no run" if not found else "more than one run")
        with self._db.reading() as sql:
            row = sql.execute(
                "SELECT trace FROM runs WHERE user_id = ? AND run_id = ?", (self._user_id, found[0].run_id)
            ).fetchone()
        if row is None:  # removed in between
            raise LookupError("no run")
        with self._db.decoding():
            return found[0], _trace().validate_json(row[0])

    def _read(self, rest: str, *values: object) -> list[RecordedRun]:
        with self._db.reading() as sql:
            rows = sql.execute(
                f"SELECT {_COLUMNS} FROM runs WHERE user_id = ? {rest}", (self._user_id, *values)
            ).fetchall()
        with self._db.decoding():
            return [
                RecordedRun(
                    run_id, datetime.fromisoformat(at), StopReason(reason), into, out, seconds, turns, model,
                    None if cost is None else _amount(cost), request,
                )
                for run_id, at, reason, into, out, seconds, turns, model, cost, request in rows
            ]  # fmt: skip


def money(cost: Decimal) -> str:
    """The exact amount, without an exponent nor useless zeros."""
    text = f"{cost:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _amount(text: str) -> Decimal:
    try:
        return Decimal(text)
    except ArithmeticError:
        raise ValueError("not an amount") from None


def _instant(moment: datetime) -> str:
    """Always as long and in UTC: the order of the texts is the order of the instants."""
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


@cache
def _trace() -> TypeAdapter[AgentRun]:
    return TypeAdapter(AgentRun)


def shortened(request: str) -> str:
    """To be shown in a list, without what only the model is told of a PDF."""
    request = _TOLD.sub("]", request)
    return request if len(request) <= _SHOWN else f"{request[:_SHOWN]}…"


def _seconds(seconds: float) -> str:
    """The commands' clock has whole seconds: no decimals to show."""
    return f"{seconds:.0f} s" if seconds >= 1 else "under 1 s"


def _cost(cost: Decimal | None) -> str:
    return "cost unknown" if cost is None else f"${money(cost)}"


def summary_lines(summary: dict, days: int) -> list[str]:
    head = f"last {days} days: {summary['runs']} runs"
    if not summary["runs"]:
        return [head]
    unknown = summary["runs_without_cost"]
    known = f"${money(summary['cost'])}" if unknown < summary["runs"] else "unknown"
    more = f" plus {unknown} runs of unknown cost" if 0 < unknown < summary["runs"] else ""
    reasons = ", ".join(f"{name} {count}" for name, count in sorted(summary["stop_reason"].items()))
    return [
        f"{head} ({reasons})",
        f"tokens: {summary['input_tokens']} input, {summary['output_tokens']} output; cost: {known}{more}",
        f"duration: median {_seconds(summary['duration_p50'])}, longest {_seconds(summary['duration_max'])}; "
        f"turns: {summary['turns_mean']:.1f} on average",
    ]


def run_line(run: RecordedRun) -> str:
    return one_line(
        f"{run.run_id[:8]} {run.ended_at.astimezone():%Y-%m-%d %H:%M} {run.stop_reason.value}, {run.turns} turns, "
        f"{run.input_tokens}+{run.output_tokens} tokens, {_seconds(run.seconds)}, {_cost(run.cost)}: {shortened(run.request or '-')}"
    )


def trace_lines(recorded: RecordedRun, run: AgentRun) -> list[str]:
    lines = [f"run {run.run_id}", run_line(recorded), f"model: {one_line(recorded.model or 'unknown')}"]
    for turn in run.turns:
        usage = turn.usage
        lines.append(f"\nturn {turn.index}: {usage.input_tokens}+{usage.output_tokens} tokens, {turn.finish_reason}")
        if turn.message:
            lines.append(f"  message: {one_line(turn.message)}")
        for position, call in enumerate(turn.proposed_calls):
            lines.append(f"  call: {one_line(call.name)} {one_line(call.arguments)}")
            if position < len(turn.results):
                outcome = Outcome(call, turn.results[position])
                lines.append(f"  {outcome.status}: {one_line(outcome.message['content'])}")
    stop = run.stop_reason.value + (f" ({one_line(run.stop_detail)})" if run.stop_detail else "")
    return [*lines, f"\nstop: {stop}", f"answer: {visible_only(run.final_message or '')}"]


def _days(text: str) -> int:
    if not (text.isascii() and text.isdecimal()) or not 0 < int(text) <= 36_500:
        raise argparse.ArgumentTypeError("a whole number of days above 0")
    return int(text)


def main(argv: list[str] | None = None) -> int:
    from iris.kept import open_kept  # here: it needs `Telemetry` from this module

    parser = argparse.ArgumentParser(
        prog="iris.runtime.telemetry", description="What the runs kept on this computer did and cost. No key needed."
    )
    parser.add_argument("run", nargs="?", help="the start of the identifier of one run, to see it turn by turn")
    parser.add_argument("--days", type=_days, default=7, help="days the summary covers (default 7)")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        telemetry = open_kept(settings).runs
        if args.run is not None:
            lines = trace_lines(*telemetry.trace(args.run))
        else:
            lines = summary_lines(telemetry.summary(timedelta(days=args.days)), args.days)
            lines += ["", *map(run_line, telemetry.latest(_LISTED))]
    except LookupError as error:
        print(f"iris: {error} begins with {one_line(args.run)}", file=sys.stderr)
        return 1
    except (ConfigError, DatabaseError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # text it cannot hold does not hide the rest
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
