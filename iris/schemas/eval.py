"""An evaluation case, what came of it, and the sums of a suite."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from iris.schemas.llm import Usage
from iris.schemas.run import StopReason
from iris.schemas.text import is_blank

Kind = Literal["result", "path", "both"]


def _texts(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) and not is_blank(v) for v in value)


def _pairs(value: Any) -> bool:
    return isinstance(value, dict) and bool(value) and _texts([*value, *value.values()])


_OUTCOMES = ("completed", "incomplete", "verification_failed")
# Every expectation there is, with the values it takes: a program checks each, but `judge`.
RESULT: dict[str, Callable[[Any], bool]] = {
    "contains": _texts,
    "not_contains": _texts,
    "stop_reason": lambda value: value in list(StopReason),
    "outcome": lambda value: value in _OUTCOMES,
    "cites": _texts,  # documents, each with a Citation that holds
    "dated": _pairs,  # a text the answer may give only together with another, its date
    "judge": lambda value: isinstance(value, str) and not is_blank(value),
}
PATH: dict[str, Callable[[Any], bool]] = {
    "tools_used": _texts,
    "tools_not_used": _texts,
    "tools_order": _texts,
    "first_tool": lambda value: isinstance(value, str) and not is_blank(value),  # the first proposed, done or not
    "results_contain": _texts,
    "max_turns": lambda value: type(value) is int and value > 0,
}


@dataclass(frozen=True)
class EvalCase:
    """`ValueError` when an expectation is not one a program can check, or the kind is another."""

    id: str
    input: str
    expectations: dict[str, Any]
    kind: Kind = "result"

    def __post_init__(self) -> None:
        if is_blank(self.id) or is_blank(self.input):
            raise ValueError("a case needs an id and an input")
        known = {**RESULT, **PATH}
        for name, value in self.expectations.items():
            if name not in known:
                raise ValueError(f"the expectation {name!r} cannot be checked; those that can: {', '.join(known)}")
            if not known[name](value):
                raise ValueError(f"the expectation {name!r} has a value it does not take")
        on_result, on_path = (any(name in names for name in self.expectations) for names in (RESULT, PATH))
        wanted = {(True, False): "result", (False, True): "path", (True, True): "both"}.get((on_result, on_path))
        if wanted is None:
            raise ValueError("a case needs at least one expectation")
        if self.kind != wanted:
            raise ValueError(f"the kind is {self.kind!r}, but the expectations are on: {wanted}")


@dataclass(frozen=True)
class EvalResult:
    case_id: str
    passed: bool
    score: float  # the share of the expectations met
    notes: list[str]  # one for each expectation not met
    run_ref: str | None  # the `run_id` of the Run; None when there was none
    result_passed: bool | None = None  # None: the case expects nothing of it
    path_passed: bool | None = None


@dataclass(frozen=True)
class SuiteReport:
    total: int
    passed: int
    failed: int
    usage: Usage  # of the Runs evaluated
    duration: timedelta
    results: tuple[EvalResult, ...] = ()
