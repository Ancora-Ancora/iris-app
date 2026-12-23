"""A goal, the marker with which the model declares it finished, and what a verification says of it."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from iris.schemas.run import AgentRun

GOAL_COMPLETE = "[GOAL_COMPLETE]"

_WRAPPED = rf"(?P<around>[*_`]*){re.escape(GOAL_COMPLETE)}(?P=around)"  # also in bold or as code
_AT_AN_END = re.compile(rf"\s*{_WRAPPED}\s*\Z|\A\s*{_WRAPPED.replace('around', 'before')}\s*")
_ANYWHERE = re.compile(_WRAPPED)
_REQUEST = (
    f"When the request is a task and every action it needs has succeeded, end your final message with {GOAL_COMPLETE}. "
    "Never write it when an action failed, was denied or is still to be done: say what is missing instead."
)


class Outcome(StrEnum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    VERIFICATION_FAILED = "verification_failed"


@dataclass(frozen=True)
class Goal:
    text: str
    checks: list[Callable[[AgentRun], tuple[bool, str]]] = field(default_factory=list)
    rubric: dict[str, str] = field(default_factory=dict)  # criterion: what it asks


@dataclass(frozen=True)
class CriterionVerdict:
    criterion: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class RubricResult:
    passed: bool
    verdicts: list[CriterionVerdict]


@dataclass(frozen=True)
class Verification:
    run_id: str
    outcome: Outcome
    failures: list[str]
    feedback: str  # for the model: what is missing; empty when completed


def with_marker(identity: str) -> str:
    """The identity that also asks the model to declare when it has finished."""
    return f"{identity}\n\n{_REQUEST}" if identity else _REQUEST


def without_marker(text: str) -> str:
    """The text as it is shown to the person."""
    while GOAL_COMPLETE in text:  # one taken away can leave another
        text = _ANYWHERE.sub("", _AT_AN_END.sub("", text))
    return text
