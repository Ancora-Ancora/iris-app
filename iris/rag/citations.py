"""The Citations of an answer, checked against the Segments its Conversation found.

An answer cites as «words of the document» [name.md#3]; other ways to write it are read too. Only the
program says that a Citation holds.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date

from iris.harness.problems import one_line
from iris.schemas.knowledge import Citation
from iris.schemas.run import AgentRun

TOOL = "search_docs"
UNDATED = "data non indicata"
# An identifier with no brackets around it; one with "://" is a web address.
_LOOSE = r"""(?<![^\s«»“”"()\[\]【】`*—–])[^\s«»“”"()\[\]【】`*—–]{1,200}\.(?:md|txt)#\d+(?:[-–]#?\d+)?"""
# The words, then what may stand between them and the identifier, in brackets of any shape or in none.
_QUOTED = re.compile(
    r'(?:«((?:[^«»]|«[^«»]*»)+)»|“([^“”]+)”|"([^"\n]+)")[\s.,;:*_`—–-]*'
    r'(?=\(?\[|\([^()\n]{1,500}#\d|【|[^«»“”"()\[\]【】\n]{1,200}\.(?:md|txt)#\d)',
    re.I,
)
_WORDS = re.compile(r'(?:«((?:[^«»]|«[^«»]*»)+)»|“([^“”]+)”|"([^"\n]+)")')
_SAME_SENTENCE = re.compile(r"(?:[^«»“”\"\[\]【】\n.!?;]|[.!?;](?!\s+[A-ZÀ-Þ]))*")
_FAR = 300  # characters between words and an identifier: beyond, they are not of one citation
_BRACKETS = re.compile(
    r"\[([^\[\]\n]{1,500}#\d[^\[\]\n]{0,500})\]|\(([^()\[\]\n]{1,500}#\d[^()\[\]\n]{0,500})\)|【([^【】\n]{1,500}#\d[^【】\n]{0,500})】"
)
_BARE = re.compile(
    r"\[[^\[\]\n]{1,500}\.(?:md|txt)#\d[^\[\]\n]{0,500}\]|\([^()\[\]\n]{1,500}\.(?:md|txt)#\d[^()\[\]\n]{0,500}\)"
    rf"|【[^【】\n]{{1,500}}\.(?:md|txt)#\d[^【】\n]{{0,500}}】|({_LOOSE})",
    re.I,
)
_ALONE = re.compile(_LOOSE, re.I)
_NAMED = re.compile(r"(.*)#(\d+)(?:\s*[-–]\s*#?(\d+))?")
_MARKS = str.maketrans(
    {"“": '"', "”": '"', "«": '"', "»": '"', "’": "'", "‘": "'", "`": None, "\u00ad": None, "\u2060": None, "\u2212": "-"}
)
_EMPHASIS = re.compile(r"(?<![^\W_])[*_]+|[*_]+(?![^\W_])")  # around words, not inside a name or a sum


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
    quotation marks and the marks of bold, italics and code do not count.
    """
    checked: dict[Checked, int] = {}
    taken = []
    for match in _QUOTED.finditer(answer):
        names, end = _names(answer, match.end(), found)
        if not names:
            continue
        taken.append((match.start(), end))
        checked.setdefault(_checked(match, names, found), match.start())
    words = {m.end(): m for m in _WORDS.finditer(answer) if not any(start <= m.start() < end for start, end in taken)}
    alone = []
    for match in _BARE.finditer(answer):
        if any(start <= match.start() < end for start, end in taken) or (match[1] and "://" in match[1]):
            continue
        name = _whole(answer, match, found) if match[1] else match[0]
        if match[1] and (said := _said(answer, match.end() - len(name), words)):
            checked.setdefault(_checked(said, [name, *_listed(name)], found), said.start())
        else:  # it names a Segment, but no words to look for
            alone.append((name, match))
    held = {one.citation.chunk_id for one in checked if one.citation}
    for name, match in alone:
        if not (match[1] and name in held):
            checked.setdefault(Checked(match[0]), match.start())
    return sorted(checked, key=checked.__getitem__)


def _checked(words: re.Match[str], names: list[str], found: Found) -> Checked:
    quoted = " ".join((words[1] or words[2] or words[3]).split())
    for name in names:
        for segment in found.get(name, ()):
            if _holds(quoted, segment.text):
                return Checked(quoted, Citation(name, segment.source_ref, quoted), segment.date)
    return Checked(quoted)


def _whole(answer: str, match: re.Match[str], found: Found) -> str:
    """The identifier without brackets that ends there; the name of a document found may hold spaces."""
    known = [n for n in found if n.endswith(match[1]) and answer.endswith(n, 0, match.end())]
    return max(known, key=len, default=match[1])


def _said(answer: str, at: int, words: dict[int, re.Match[str]]) -> re.Match[str] | None:
    """The words quoted before the identifier that begins there, in its sentence; each only once."""
    end = max(answer.rfind(mark, max(0, at - _FAR), at) for mark in "»”\"") + 1
    return words.pop(end, None) if end and _SAME_SENTENCE.fullmatch(answer, end, at) else None


def _names(answer: str, at: int, found: Found) -> tuple[list[str], int]:
    """The identifiers in the brackets that begin here, or the one without, and where they end."""
    names: list[str] = []
    if not answer.startswith(("[", "(", "【"), at):
        if (alone := _ALONE.match(answer, at)) and "://" not in alone[0]:
            return list(_listed(alone[0])), alone.end()
        known = [n for n in found if answer.startswith(n, at) and not answer[at + len(n) : at + len(n) + 1].isdecimal()]
        return known[:1], at + len(known[0]) if known else at
    if answer.startswith("([", at):
        at += 1
    while answer.startswith(("[", "(", "【"), at):
        known = next((n for n in found if answer.startswith(f"[{n}]", at)), None)  # a name may hold any character
        if known is not None:
            names.append(known)
            at += len(known) + 2
        elif match := _BRACKETS.match(answer, at):
            names += _listed(match[1] or match[2] or match[3])
            at = match.end()
        else:
            break
    return names, at


def _listed(inside: str) -> Iterator[str]:
    """`a.md#1, 2`, `a.md#1-2` and the like, one by one."""
    inside = inside.replace("`", "").strip()
    yield inside
    source = ""
    for part in re.split(r"\s*[,;]\s*|\s+e\s+", inside):
        if match := _NAMED.fullmatch(part):
            source = match[1] or source
            first, last = int(match[2][:9]), int((match[3] or match[2])[:9])
            for position in range(first, min(last, first + 20) + 1):
                yield f"{source}#{position}"
        elif source and part.isdecimal():
            yield f"{source}#{part}"


def _holds(quoted: str, text: str) -> bool:
    wanted, text = _plain(quoted), _plain(text)
    if not re.search(r"\w", wanted):
        return False
    # Whole words, and whole numbers: neither «500» of 1.500, nor «5» of -5.
    before = r"(?<!\w)(?<!\d[.,])(?<!^[-+])(?<!\s[-+])" if wanted[0].isdigit() else r"(?<!\w)"
    after = r"(?!\w)(?![.,]\d)" if wanted[-1].isdigit() else r"(?!\w)"
    return re.search(before + re.escape(wanted) + after, text) is not None


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_MARKS)
    return " ".join(_EMPHASIS.sub("", text).split())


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
