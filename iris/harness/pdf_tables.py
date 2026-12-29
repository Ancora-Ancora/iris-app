"""The ruled tables of a page of a PDF, written as Markdown. It works on the page objects that `iris/harness/pdf.py` hands it.

A table is rebuilt whole, or left to the plain text: a value beside a wrong name is worse than a table that is no table."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

TABLE_ROWS = TABLE_COLUMNS = 2
_SAME_LINE = 3  # points between the tops, or the feet, of two words of one line
_SLACK = 1  # points by which a word may pass a border, and two borders differ
_JOINED = 3  # points within which `pdfplumber` takes two lines for one border

Box = tuple[float, float, float, float]  # x0, top, x1, bottom


@dataclass(frozen=True)
class Piece:
    """A ruled table of a page, or one ruled row."""

    box: Box
    columns: tuple[float, ...]  # the vertical borders, from the left: of a table left alone too
    rows: tuple[tuple[str, ...], ...] | None  # cells joined and escaped; None: it cannot be rebuilt
    is_table: bool  # not a single row, nor a single column


def is_table(found: Any) -> bool:
    """Whether what `find_tables` gives is a table for the choice of the Reading."""
    return len(found.rows) >= TABLE_ROWS and max(len(row.cells) for row in found.rows) >= TABLE_COLUMNS


def pieces(page: Any, is_drawn: Callable[[dict], bool]) -> list[Piece]:
    """What is ruled in a page, from the top, then from the left; `is_drawn` tells the characters that the text leaves out."""
    tables = page.find_tables()
    if not tables:
        return []
    words = page.filter(lambda thing: not is_drawn(thing)).extract_words(return_chars=True)
    drawn = [char for char in page.chars if is_drawn(char)]
    found = []
    for table in tables:
        box = table.bbox
        alone = not any(other is not table and _overlap(box, other.bbox) for other in tables)
        clear = not any(_touch(_box(image), box) for image in page.images) and not any(_is_of(char, box) for char in drawn)
        rows = _rows(page, table, words) if alone and clear else None
        columns = tuple(sorted({cell[0] for cell in table.cells} | {box[2]}))
        found.append(Piece(box, columns, rows, is_table(table)))
    return sorted(found, key=lambda piece: (round(piece.box[1], 3), piece.box[0]))  # rounded: one height may come as two sums


def text(page: Any, rebuilt: list[tuple[Piece, tuple[str, ...], tuple[tuple[str, ...], ...]]]) -> str:
    """The text of a page with its tables rebuilt, each given with its headings and its rows, in the order of `pieces`."""
    taken = {
        id(char)
        for word in page.extract_words(return_chars=True)
        if any(_is_of(word, piece.box) for piece, _, _ in rebuilt)
        for char in word["chars"]
    }
    rest = page.filter(lambda thing: id(thing) not in taken).extract_text_lines(return_chars=False)
    before: list[list[str]] = [[] for _ in range(len(rebuilt) + 1)]  # the lines before each table, and those after the last
    for line in rest:
        place = next((number for number, (piece, _, _) in enumerate(rebuilt) if line["top"] < piece.box[1]), len(rebuilt))
        before[place].append(line["text"])
    parts = []
    for written, table in zip(before, [*(_markdown(headings, rows) for _, headings, rows in rebuilt), ""]):
        parts += ["\n".join(written), table]
    return "\n\n".join(part for part in parts if part)


def lines(words: list[dict]) -> list[list[dict]]:
    """The words of each line."""
    found: list[list[dict]] = []
    for word in sorted(words, key=lambda w: w["top"]):
        # a tall word may come before the line above it
        line = next((line for line in reversed(found) if any(_beside(word, other) for other in line)), None)
        if line:
            line.append(word)
        else:
            found.append([word])
    return found


def _beside(word: dict, other: dict) -> bool:
    """Whether two words are of one line: they share the top, the foot, as two sizes do, or most of the taller one, as a superscript does."""
    if any(abs(word[side] - other[side]) <= _SAME_LINE for side in ("top", "bottom")):
        return True
    shared = min(word["bottom"], other["bottom"]) - max(word["top"], other["top"])
    return shared > max(word["bottom"] - word["top"], other["bottom"] - other["top"]) / 2


def _markdown(headings: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> str:
    written = [f"| {' | '.join(row)} |" for row in (headings, *rows)]
    return "\n".join([written[0], "|" + "---|" * len(headings), *written[1:]])


def _rows(page: Any, table: Any, words: list[dict]) -> tuple[tuple[str, ...], ...] | None:
    """What each cell says, or None when it cannot be told for certain."""
    grid = [row.cells for row in table.rows]
    if not _is_whole(grid, table.bbox) or _has_drawing(page, table):
        return None
    held: dict[Box, list[dict]] = {cell: [] for row in grid for cell in row}
    for word in words:
        if not _is_of(word, table.bbox):
            continue
        cell = next((cell for cell in held if _has_middle(cell, word)), None)
        if cell is None or not _is_inside(_box(word), cell, _SLACK) or any(_is_turned(char) for char in word["chars"]):
            return None
        held[cell].append(word)
    if not any(held.values()):
        return None
    rows = []
    for row in grid:
        written = [lines(held[cell]) for cell in row]
        if sum(len(cell) > 1 for cell in written) > 1:  # they may be rows with no line between them
            return None
        rows.append(tuple(_joined(cell) for cell in written))
    return tuple(rows)


def _joined(cell: list[list[dict]]) -> str:
    words = (word["text"] for line in cell for word in sorted(line, key=lambda w: w["x0"]))
    return " ".join(words).replace("|", "\\|")


def _is_whole(grid: list[list[Box | None]], box: Box) -> bool:
    """Whether every place has its cell, which ends where the next begins: `pdfplumber` gives None for one that is missing or
    covered, and says nothing of a last one that ends before the others."""
    if any(cell is None for row in grid for cell in row):
        return False
    across = [cell[0] for cell in grid[0]] + [box[2]]
    down = [row[0][1] for row in grid] + [box[3]]
    return all(
        abs(side - border) <= _SLACK
        for number, row in enumerate(grid)
        for place, cell in enumerate(row)
        for side, border in zip(cell, (across[place], down[number], across[place + 1], down[number + 1]))
    )


def _has_drawing(page: Any, table: Any) -> bool:
    """Whether some shape in the table, whose cells are whole, is neither a border nor a background. One that goes on beyond the table
    counts too: a side without its border would leave a column out."""
    box = table.bbox
    across = [box[0], *(cell[2] for cell in table.rows[0].cells)]
    down = [box[1], *(row.cells[0][3] for row in table.rows)]
    for shape in (*page.rects, *page.lines, *page.curves):
        sides = list(_sides(shape))
        if _is_behind(shape, sides, box):
            continue
        for side in sides:
            if not _touch(side, box, _SLACK):
                continue
            on_border = any(abs(side[0] - at) <= _JOINED and abs(side[2] - at) <= _JOINED for at in across) or any(
                abs(side[1] - at) <= _JOINED and abs(side[3] - at) <= _JOINED for at in down
            )
            if not (on_border and _is_inside(side, box, _JOINED)):
                return True
    return False


def _sides(shape: dict) -> Iterator[Box]:
    """The box of each side of a shape; that of a diagonal is on no border."""
    x0, top, x1, bottom = _box(shape)
    if shape["object_type"] == "line":
        yield x0, top, x1, bottom
    elif shape["object_type"] == "rect":
        yield from ((x0, top, x1, top), (x0, bottom, x1, bottom), (x0, top, x0, bottom), (x1, top, x1, bottom))
    else:
        at = start = shape["path"][0][1]
        for _, *points in [*shape["path"][1:], *([("l", start)] if shape["fill"] else [])]:
            points = [at, *(points or [start])]  # with the points that bend it: a curve may leave a border and come back
            at = points[-1]
            xs, ys = zip(*points)
            yield min(xs), min(ys), max(xs), max(ys)


def _is_behind(shape: dict, sides: list[Box], box: Box) -> bool:
    """Whether the whole table is within the shape; its sides may be those of the table, and go on."""
    if shape["object_type"] == "line" or not sides:
        return False
    x0, top, x1, bottom = zip(*sides)
    within = (box[0] + _JOINED, box[1] + _JOINED, box[2] - _JOINED, box[3] - _JOINED)
    return _is_inside(box, (min(x0), min(top), max(x1), max(bottom)), _JOINED) and not any(_touch(side, within) for side in sides)


def _is_of(thing: dict, box: Box) -> bool:
    """Whether a word, or a character, is of the table: one of a line close by may only graze the border."""
    x0, top, x1, bottom = _box(thing)
    if x1 - x0 <= 2 * _SLACK:  # a dot may be thinner than the slack, and a sign of no known width, as €, has none
        across = box[0] <= (x0 + x1) / 2 <= box[2]
    else:
        across = min(x1, box[2]) - max(x0, box[0]) > _SLACK
    down = min(bottom, box[3]) - max(top, box[1])
    return across and (down > _JOINED or box[1] <= (top + bottom) / 2 <= box[3])


def _has_middle(cell: Box, word: dict) -> bool:
    """Whether the word stands in the cell: a thin one near a border is within the slack of two. What starts on a border is after it."""
    x0, top, x1, bottom = _box(word)
    return cell[0] <= (x0 + x1) / 2 < cell[2] and cell[1] <= (top + bottom) / 2 < cell[3]


def _is_turned(char: dict) -> bool:
    across, up = char["matrix"][:2]  # `upright` is true for one upside down
    return across <= 0 or up != 0


def _box(thing: dict) -> Box:
    return thing["x0"], thing["top"], thing["x1"], thing["bottom"]


def _is_inside(one: Box, other: Box, slack: float) -> bool:
    return one[0] >= other[0] - slack and one[1] >= other[1] - slack and one[2] <= other[2] + slack and one[3] <= other[3] + slack


def _touch(one: Box, other: Box, slack: float = 0) -> bool:
    return one[0] <= other[2] + slack and other[0] <= one[2] + slack and one[1] <= other[3] + slack and other[1] <= one[3] + slack


def _overlap(one: Box, other: Box) -> bool:
    return one[0] < other[2] and other[0] < one[2] and one[1] < other[3] and other[1] < one[3]
