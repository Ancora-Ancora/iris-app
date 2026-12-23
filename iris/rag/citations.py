"""The Citations of an answer, checked against the Segments its Conversation found.

An answer cites as «words of the document» [name.md#3]. Only the program says that a Citation holds.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date

from iris.harness.problems import one_line
from iris.schemas.knowledge import Citation
from iris.schemas.run import AgentRun

TOOL = "search_docs"
UNDATED = "data non indicata"
_QUOTED = re.compile(r"«((?:[^«»]|«[^«»]*»)+)»\s*\[([^\n]{1,500}?#\d+)\]")
_BARE = re.compile(r"\[([^\[\]\n]+\.(?:md|txt)#\d+)\]", re.IGNORECASE)
_MARKS = str.maketrans({"“": '"', "”": '"', "«": '"', "»": '"', "’": "'", "‘": "'", "*": None, "`": None})


@dataclass(frozen=True)
class Segment:
    """What a search gave of a Segment, read again from the Run."""

    source_ref: str
    date: date | None
    text: str


@dataclass(frozen=True)
class Checked:
    """A Citation as written; `citation` is None when it does not hold."""

    quoted: str
    citation: Citation | None = None
    date: date | None = None


Found = dict[str, set[Segment]]  # by identifier: a document indexed again may have given two texts


def found_segments(runs: Iterable[AgentRun]) -> Found:
    """The Segments the searches of these Runs gave to the model."""
    found: Found = {}
    for run in runs:
        for turn in run.turns:
            for call, result in zip(turn.proposed_calls, turn.results):
                if call.name == TOOL and result.error is None:
                    for name, segment in _given(result.content):
                        found.setdefault(name, set()).add(segment)
    return found


def _given(content: str) -> Iterator[tuple[str, Segment]]:
    try:
        for item in json.loads(content)["segments"]:
            day = None if item["date"] == UNDATED else date.fromisoformat(item["date"])
            yield item["id"], Segment(item["source"], day, item["text"])
    except (ValueError, TypeError, KeyError):
        return


def check(answer: str, found: Found) -> list[Checked]:
    """Every Citation in the answer, in order, each once.

    One holds when its Segment was found and its words are there, whole; spaces, the shape of
    quotation marks and the marks of bold and code do not count.
    """
    checked: dict[Checked, int] = {}
    taken = []
    for match in _QUOTED.finditer(answer):
        taken.append(match.span())
        quoted, name = " ".join(match[1].split()), match[2]
        holding = next((s for s in found.get(name, ()) if _holds(quoted, s.text)), None)
        one = Checked(quoted)
        if holding is not None:
            one = Checked(quoted, Citation(name, holding.source_ref, quoted), holding.date)
        checked.setdefault(one, match.start())
    for match in _BARE.finditer(answer):  # it names a Segment, but no words to look for
        if not any(start <= match.start() < end for start, end in taken):
            checked.setdefault(Checked(match[0]), match.start())
    return sorted(checked, key=checked.__getitem__)


def _holds(quoted: str, text: str) -> bool:
    wanted, text = _plain(quoted), _plain(text)
    if not re.search(r"\w", wanted):
        return False
    return re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", text) is not None


def _plain(text: str) -> str:
    return " ".join(text.translate(_MARKS).split())


def source_lines(answer: str, runs: Iterable[AgentRun]) -> list[str]:
    """The Citations of an answer for the terminal, one a line."""
    lines = []
    for one in check(answer, found_segments(runs)):
        if one.citation is None:
            lines.append(one_line(f"[citation not verified: {one.quoted}]"))
        else:
            day = one.date.isoformat() if one.date else "no date"
            lines.append(one_line(f"[source: {one.citation.source_ref}, {day}: «{one.quoted}»]"))
    return lines
