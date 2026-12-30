"""The reports of the suite: one new file for each time it runs, with the Runs whole (ADR-0013)."""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from iris.config import PROJECT_ROOT
from iris.schemas.eval import EvalResult
from iris.schemas.run import AgentRun, run_as_dict
from iris.schemas.text import writable

REPORTS = PROJECT_ROOT / "reports"
SIMULATED = "simulated"
MINIMAL = "minimal"  # the harness of a report
COMPLETE = "deepagents"
_PACKAGES = ("iris", "openai", "anthropic", "langchain", "deepagents")
_log = logging.getLogger(__name__)


_Count = Annotated[int, Field(ge=0)]


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Attempt(_Part):
    """One case as it was, what came of it and its Run, if there was one."""

    case: dict
    result: EvalResult
    run: AgentRun | None

    @field_validator("run")
    @classmethod
    def _finished(cls, run: AgentRun | None) -> AgentRun | None:
        if run is not None and (run.ended_at is None or run.stop_reason is None):
            raise ValueError("a run in progress")
        return run


class Report(_Part):
    at: datetime  # when the suite ended
    model: str  # `simulated`, or the one asked
    versions: dict[str, str]
    harness: str = ""  # empty in the reports written before harnesses were named
    mode: str = ""  # empty in the reports written before Modes were named
    complete: bool  # False when the suite was interrupted
    total: _Count
    passed: _Count
    input_tokens: _Count
    output_tokens: _Count
    other_tokens: _Count  # of earlier Conversations, summaries and the judge, not in the two above
    seconds: Annotated[float, Field(ge=0, le=1e9, allow_inf_nan=False)]
    attempts: tuple[Attempt, ...]


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def write(report: Report, folder: Path) -> Path:
    """A new file, whatever is there already."""
    data = report.model_dump(mode="json", exclude={"attempts"})
    data["attempts"] = [
        {
            "case": a.case,
            "result": TypeAdapter(EvalResult).dump_python(a.result, mode="json"),
            "run": None if a.run is None else run_as_dict(a.run),
        }
        for a in report.attempts
    ]
    text = writable(json.dumps(data, ensure_ascii=False, indent=1))
    folder.mkdir(parents=True, exist_ok=True)
    kind = SIMULATED if report.model == SIMULATED else "live"
    stem = f"{report.at.astimezone(timezone.utc):%Y%m%d-%H%M%S}"
    number = 1
    while True:
        name = f"{stem}-{number:02d}"  # in the order they were written, live and simulated together
        if not any(folder.glob(f"{name}-*.json")):
            path = folder / f"{name}-{kind}.json"
            try:
                with path.open("x", encoding="utf-8") as file:
                    file.write(text)
                return path
            except FileExistsError:  # by another suite, just now
                pass
        number += 1


def latest(folder: Path, limit: int | None = None) -> list[tuple[str, Report]]:
    """(name, report), the last written first; one that cannot be read is left out."""
    found: list[tuple[str, Report]] = []
    for path in sorted(folder.glob("*.json"), key=lambda p: p.name, reverse=True):
        if len(found) == limit:
            break
        try:
            found.append((path.stem, _read(path, path.stat().st_mtime_ns)))
        except (OSError, ValueError) as error:
            _log.debug("a report could not be read: %s", type(error).__name__)
    return found


def named(folder: Path, name: str) -> Report:
    """The report of that name; `LookupError` when it is not there or cannot be read."""
    if any(path.stem == name for path in folder.glob("*.json")):
        path = folder / f"{name}.json"
        try:
            return _read(path, path.stat().st_mtime_ns)
        except (OSError, ValueError):
            pass
    raise LookupError("no report")


@lru_cache(maxsize=64)
def _read(path: Path, changed: int) -> Report:
    """A report never changes: the page asks for them again every second."""
    return Report.model_validate_json(path.read_text(encoding="utf-8"))
