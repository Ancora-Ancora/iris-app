"""The Markdown tables of a text, for who cuts it and for who cites it."""

from __future__ import annotations

import re
from dataclasses import dataclass

_BAR = re.compile(r"(?<!\\)\|")  # one written \| is text of a cell
_MARK = re.compile(r"(?:\s*(?:>|[-+*]\s|\d{1,9}[.)]\s+(?=\|)))+")  # of the list or the block quoted a table begins in


@dataclass(frozen=True)
class Table:
    """Where a table is in its text."""

    start: int  # of the line of the headings
    rows: int  # where the first row begins, after the line of dashes
    end: int  # of the last row, with its line end


def tables(text: str) -> list[Table]:
    """The tables of a text, in order, also those without rows."""
    lines = re.findall(r"[^\n]*\n|[^\n]+", text)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    found = []
    at = 0
    while at + 1 < len(lines):
        if not (_BAR.search(lines[at]) and _is_rule(lines[at + 1])):
            at += 1
            continue
        end = at + 2
        while end < len(lines) and _BAR.search(lines[end]):
            end += 1
        found.append(Table(starts[at], starts[at + 2], starts[end]))
        at = end
    return found


def cells(line: str) -> tuple[str, ...]:
    """What the cells of a line hold; the empty ones are left out."""
    return tuple(cell.replace("\\|", "|") for part in _BAR.split(line) if (cell := part.strip()))


def headings(line: str) -> tuple[str, ...]:
    """The cells of the first line of a table, without the mark of a list before it."""
    mark = _MARK.match(line)
    return cells(line[mark.end() :] if mark else line)


def _is_rule(line: str) -> bool:
    return "-" in line and not line.strip("|-: \t\r\n")
