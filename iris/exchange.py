"""What the person saw of each request, and its record as text, to be saved with the Conversation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from typing import Annotated, Any

from pydantic import BeforeValidator, TypeAdapter

from iris.harness.database import DatabaseError
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.schemas.effect import Shown
from iris.schemas.run import AgentRun, Turn

_MAX_TITLE = 200


class Fault(StrEnum):
    ACCESS = "access"  # the model cannot be used as configured, e.g. no sign-in
    UNEXPECTED = "unexpected"


@dataclass(frozen=True)
class Failure:
    """Why a request ended without a Run."""

    fault: Fault
    detail: str


class Answer(StrEnum):
    WAITING = "waiting"
    YES = "yes"
    NO = "no"


@dataclass(frozen=True)
class Asked:
    """A critical call put to the person: what they were shown of it and their answer."""

    number: int  # given by the server, never repeated while it runs
    turn: int  # the index of its Turn
    position: int  # of the call in its Turn, from 0
    shown: Shown
    answer: Answer


def _as_saved_now(record: Any) -> Any:
    """A question saved when only messages were asked about, in the form of now."""
    message = ("name", "channel", "address")
    if not isinstance(record, dict) or "shown" in record or not {*message, "text"} <= record.keys():
        return record  # of now, or neither: then the validation refuses it
    facts = [(key, record[key]) for key in message]
    return {**record, "shown": {"action": "send_message", "facts": facts, "text": record["text"]}}


@dataclass(frozen=True)
class Limits:
    """The limits of each Run; None is no limit."""

    turns: int | None
    seconds: int | None
    tokens: int | None


@dataclass(frozen=True)
class Exchange:
    """One request and what came of it so far."""

    request: str
    protected: bool = False
    turns: tuple[Turn, ...] = ()
    run: AgentRun | None = None  # None until it ends, and for good after a failure
    failure: Failure | None = None
    compacted: bool = False  # the Context was compacted to pursue this request
    restarted: bool = False
    asked: tuple[Annotated[Asked, BeforeValidator(_as_saved_now)], ...] = ()
    current: tuple[Outcome, ...] = ()  # the Turn in progress, in call order
    limits: Limits | None = None  # those its Run had
    attachments: tuple[str, ...] = ()  # the names of the files sent with it
    mode: str | None = None  # the Mode it was pursued in; None for one saved before Modes

    @property
    def ended(self) -> bool:
        return self.run is not None or self.failure is not None


def title_of(exchanges: Sequence[Exchange]) -> str:
    """How a Conversation is called: the first request with a Run, on one line of at most 200 characters."""
    first = next(e for e in exchanges if e.run is not None)
    return one_line(first.request)[:_MAX_TITLE]


def exchanges_as_text(exchanges: Sequence[Exchange]) -> str:
    """JSON of the exchanges whose Run ended: the others are not part of the Conversation."""
    kept = tuple(e for e in exchanges if e.run is not None)
    return json.dumps(_exchanges().dump_python(kept, mode="json"), ensure_ascii=False)


def read_exchanges(text: str | None) -> tuple[Exchange, ...]:
    """The exchanges of a record, none without one; `DatabaseError` when it cannot be read."""
    try:
        return () if text is None else _exchanges().validate_json(text)
    except ValueError:  # its text would repeat the record
        raise DatabaseError("cannot use the saved conversation: its record cannot be read") from None


@cache
def _exchanges() -> TypeAdapter[tuple[Exchange, ...]]:
    return TypeAdapter(tuple[Exchange, ...])
