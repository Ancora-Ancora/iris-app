"""Whether a Citation supports a value of a table, decided without a model."""

from __future__ import annotations

from dataclasses import dataclass

from iris.rag.citations import contains
from iris.schemas.knowledge import Citation


@dataclass(frozen=True)
class CellRef:
    """A cell of a table: its document, the headings of its row and column, its value."""

    source_ref: str
    row: str
    column: str
    value: str


def citation_supports(citation: Citation, cell: CellRef) -> bool:
    return missing(citation, cell) is None


def missing(citation: Citation, cell: CellRef) -> str | None:
    """Why the Citation does not support the value of the cell; None when it does."""
    if citation.source_ref != cell.source_ref:
        return "it is of another document"
    lines = citation.quoted.split("\n")
    with_value = [line for line in lines if contains(cell.value, line)]
    if not with_value:
        return "the value is missing"
    if not any(contains(cell.row, line) for line in with_value):
        return "the heading of the row is not on the line of the value"
    if not any(contains(cell.column, line) for line in lines):
        return "the heading of the column is missing"
    return None
