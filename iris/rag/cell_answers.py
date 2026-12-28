"""The questions on cells of tables, and what an answer to one of them counts in a comparison of chunkings."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from iris.harness.problems import describe, one_line, validation_problems
from iris.rag.citations import Found, check, contains, found_segments, without_sources
from iris.rag.support import CellRef, citation_supports
from iris.rag.tables import cells
from iris.schemas.run import AgentRun, StopReason
from iris.verification.goal import without_marker

_QUOTED = re.compile(r'«(?:[^«»]|«[^«»]*»)*»|“[^“”]*”|"[^"\n]*"|`[^`\n]*`')
_LEAD = re.compile(r"(?:\s*(>|[-+*]\s|\d{1,9}[.)]\s))+")  # of a line quoted or in a list; group 1: the last mark
_EMPHASIS = re.compile(r"[*_`]")
_AFTER_ROW = " .,;:—–-"  # what may be left between a row and the name of its source, or after it
_BEFORE_UNIT = re.compile(r"(?<=\d)([*_]*)\s*([*_]*)(?=[^\W\d_]|[%‰°€$£¥])")
_AFTER_SIGN = re.compile(r"(?<=[€$£¥])([*_]*)\s*([*_]*)(?=\d)")


class CompareError(Exception):
    """The chunkings cannot be compared; the message may be shown."""


_Text = Annotated[str, Field(min_length=1)]


class _Cell(BaseModel):
    model_config = ConfigDict(strict=True)

    source_ref: _Text
    row: _Text
    column: _Text
    value: _Text


class _Line(BaseModel):
    model_config = ConfigDict(strict=True)

    id: _Text
    question: _Text
    cell: _Cell
    accept: Annotated[list[Annotated[list[_Text], Field(min_length=1)]], Field(min_length=1)]


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    cell: CellRef
    accept: tuple[tuple[str, ...], ...]  # alternatives, each of texts that must all be in the answer


def read_questions(path: Path) -> list[Question]:
    """One JSON object a line; `CompareError` names the line that is not a question."""
    found: dict[str, Question] = {}
    for number, line in enumerate(text_of_file(path).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            read = _Line.model_validate_json(line)
        except ValidationError as error:
            raise CompareError(f"{path.name}, line {number}: {describe(validation_problems(error))}") from None
        if read.id in found:
            raise CompareError(f"{path.name}, line {number}: the id {read.id} is that of another question")
        accept = tuple(map(tuple, read.accept))
        found[read.id] = Question(read.id, read.question, CellRef(**read.cell.model_dump()), accept)
    if not found:
        raise CompareError(f"no questions in {path.name}")
    return list(found.values())


def text_of_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise CompareError(f"{path.name} is not valid UTF-8") from None
    except OSError as error:
        raise CompareError(f"{path.name} cannot be read: {error.strerror or type(error).__name__}") from None


def right(answer: str, accept: Sequence[Sequence[str]], found: Found | None = None) -> bool:
    """Whether the answer gives the value itself.

    A row of a table that it quotes, or copies from what was `found`, also holds other values, and
    what names a source says nothing: neither counts.
    """
    found = found or {}
    said = _without_copies(without_marker(answer), found)
    said = _QUOTED.sub(lambda quoted: " " if "|" in quoted[0] else quoted[0], said)
    said = _spaced(without_sources(said, found))
    return any(all(contains(_spaced(text), said) for text in way) for way in accept)


def _without_copies(answer: str, found: Found) -> str:
    """The answer without the rows that are lines of a Segment found; one of a single cell holds no other value."""
    lines = (line for segments in found.values() for one in segments for line in one.text.split("\n"))
    rows = {row for line in lines for row in _readings(line)}
    rows = {row for row in rows if len(row) > 1}
    kept = []
    for line in answer.split("\n"):
        if _readings(line) & rows or _readings(without_sources(line, found).rstrip(_AFTER_ROW)) & rows:
            continue
        start, end = line.find("|"), line.rfind("|") + 1
        if _readings(line[start:end]) & rows:  # with words, or a quotation mark, beside it
            line = f"{line[:start]} {line[end:]}"
        kept.append(line)
    return "\n".join(kept)


def _readings(line: str) -> set[tuple[str, ...]]:
    """The cells of a line, whatever the spaces, the emphasis and the bars at its ends.

    The marks before it and the brackets around it may be of the line or of its own cells: it is read
    with them, without them, and without all the marks but the last ("- 1. Gru | 5 €").
    """
    lead = _LEAD.match(line)
    found = set()
    for start in {0, lead.start(1), lead.end()} if lead else {0}:
        plain = _EMPHASIS.sub("", line[start:]).strip()
        found.add(_cells(plain))
        if plain.startswith("(") and plain.endswith(")"):
            found.add(_cells(plain[1:-1].rstrip(" ,;")))  # what may be left there of the name of a source
    return found


def _cells(plain: str) -> tuple[str, ...]:
    return cells(" ".join(plain.split()).casefold())


def _spaced(text: str) -> str:
    """With a space between each number and its unit or currency sign, written or not."""
    return _AFTER_SIGN.sub(r"\1 \2", _BEFORE_UNIT.sub(r"\1 \2", text))


@dataclass(frozen=True)
class Answered:
    """What came of one question with one chunking."""

    question: Question
    run: AgentRun | None = None
    failed: str | None = None  # an error: the comparison is not complete
    stopped: str | None = None  # a limit of IRIS, or a denial: an answer missing
    right: bool = False
    supporting: int = 0
    not_supporting: int = 0
    unverified: int = 0
    found: bool = False  # the cell, whole in a Segment that the question itself finds
    tokens: int = 0
    archived: bool = False  # a result was over the size that IRIS shows whole
    asked_again: int = 0  # requests that the service had failed

    @property
    def right_and_supported(self) -> bool:
        return self.right and self.supporting > 0


def judged(question: Question, run: AgentRun) -> Answered:
    """The answer of a Run and its Citations; one that did not complete has neither."""
    if run.stop_reason is not StopReason.COMPLETED:
        why = one_line(f"{run.stop_reason}: {run.stop_detail or 'no more is known'}")
        if run.stop_reason is StopReason.ERROR:
            return Answered(question, run, failed=why)
        return Answered(question, run, stopped=why)
    said = without_marker(run.final_message or "")
    found = found_segments([run])
    supporting = not_supporting = unverified = 0
    for one in check(said, found):
        if one.citation is None or one.citation.source_ref != question.cell.source_ref:
            unverified += 1
        elif citation_supports(replace(one.citation, quoted=one.extract), question.cell):
            supporting += 1
        else:
            not_supporting += 1
    return Answered(
        question, run, right=right(said, question.accept, found),
        supporting=supporting, not_supporting=not_supporting, unverified=unverified,
    )  # fmt: skip


@dataclass(frozen=True)
class Numbers:
    """Of one chunking: the first four are those of R11, the others tell where a value was lost."""

    right: int
    supporting: int
    not_supporting: int
    segments: int
    right_and_supported: int
    unverified: int
    whole: int
    found: int
    archived: int
    tokens: int
