"""The ruled tables of a page of a PDF, written as Markdown. It works on the page objects that `iris/harness/pdf.py` hands it.

A table is rebuilt whole, or left to the plain text: a value beside a wrong name is worse than a table that is no table."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

TABLE_ROWS = TABLE_COLUMNS = 2
TABLES_VERSION = 1  # of the rebuilding: raised when it writes another text, so that the PDFs are indexed again
_SAME_LINE = 3  # points between the tops, or the feet, of two words of one line
_SLACK = 1  # points by which a word may pass a border, and two borders differ
_JOINED = 3  # points within which `pdfplumber` takes two lines for one border
_THIN = 8  # points: an empty row or column no larger is taken for the inside of a border, and so is what parts two pieces
_SAME_COLUMN = 3  # points by which a border may move from a page to the next, or over a double line
_BETWEEN = 1  # lines of words that may be over a table that goes on, as a header, and under it on the page before, as a footer
_SAME_SIZE = 0.1  # points: the size of a character is measured, and its last decimals change with its place
_SUBSET = re.compile(r"[A-Z]{6}\+")  # before the name of a font held in part: two parts of one font have two

Box = tuple[float, float, float, float]  # x0, top, x1, bottom


@dataclass(frozen=True)
class Piece:
    """A ruled table of a page, or one ruled row."""

    box: Box
    columns: tuple[float, ...]  # the vertical borders, from the left: of a table left alone too
    rows: tuple[tuple[str, ...], ...] | None  # cells joined and escaped; None: it cannot be rebuilt
    is_table: bool  # not a single row, nor a single column
    apart: bool | None  # its first row is set apart by its font from those under it, in some column after the first; if parted by a double line, that of any part, and unknown if one is or if the first has merged cells; None: unknown
    apart_whole: bool  # so in all those that can tell
    above: int  # lines of words over it
    below: int  # and under it
    parted: bool = False  # a single row with another near it, as if a double line parted them


@dataclass(frozen=True)
class Begun:
    """What a page leaves to the next: its last piece, and the first row of the page where that table begins: a page whose own first row is
    its headings begins it anew."""

    columns: tuple[float, ...]
    below: int  # lines of words under it
    first: tuple[str, ...] | None  # None: nothing is known of it
    set_apart: bool  # whether `first` may be repeated as the headings: its font sets it apart, and no page since may be of another table
    after_table: bool  # whether the page, or one it goes on from, has a ruled table
    table: tuple[float, ...]  # the vertical borders of the last of them, whole: not those of its last rows, if merged; nothing when text parts it from the page after


Rebuilt = tuple[Piece, tuple[str, ...], tuple[tuple[str, ...], ...]]  # with its headings and its rows


def is_table(found: Any) -> bool:
    """Whether what `find_tables` gives is a table for the choice of the Reading."""
    return len(found.rows) >= TABLE_ROWS and max(len(row.cells) for row in found.rows) >= TABLE_COLUMNS


def pieces(page: Any, is_drawn: Callable[[dict], bool], in_columns: Callable[[list[dict]], bool]) -> list[Piece]:
    """What is ruled in a page, from the top, then from the left; `is_drawn` tells the characters that the text leaves out, and
    `in_columns` whether the words between two borders are in columns of their own."""
    finder = page.debug_tablefinder()
    tables = finder.tables
    if not tables:
        return []
    words = page.filter(lambda thing: not is_drawn(thing)).extract_words(return_chars=True)
    drawn = [char for char in page.chars if is_drawn(char)]
    found = []
    for table in tables:
        box = table.bbox
        alone = not any(other is not table and _overlap(box, other.bbox) for other in tables)
        clear = not any(_touch(_box(image), box) for image in page.images) and not any(_is_of(char, box) for char in drawn)
        rows = _rows(page, table, words, in_columns) if alone and clear else None
        around = [word for word in words if not _is_of(word, box)]
        columns = tuple(sorted({cell[0] for cell in table.cells} | {box[2]}))
        above = len(lines([word for word in around if _middle(word) < box[1]]))
        below = len(lines([word for word in around if _middle(word) > box[3]]))
        apart, whole = _apart(table, words) if alone else (None, False)
        found.append(Piece(box, columns, rows, is_table(table), apart, whole, above, below))
    in_tables = {cell for table in tables for cell in table.cells}
    boxes = [Piece(cell, (cell[0], cell[2]), None, False, None, False, 0, 0) for cell in finder.cells if cell not in in_tables]
    return _with_parted(found, boxes, words)


def _place(piece: Piece) -> tuple[float, float]:
    return round(piece.box[1], 3), piece.box[0]  # rounded: one height may come as two sums


def _with_parted(found: list[Piece], boxes: list[Piece], words: list[dict]) -> list[Piece]:
    """The pieces, with those of a table parted by a double line, that the upright borders do not cross, as one that cannot be rebuilt.
    `boxes` are those of one cell, that are no pieces: they count only as a band between two."""
    whole = []
    for run in _runs(sorted([*found, *boxes], key=_place), words):
        if len(run) == 1 or not any(piece.is_table for piece in run):  # single rows alone are text
            whole += [replace(piece, parted=len(run) > 1) for piece in run if piece not in boxes]
            continue
        first = run[0]
        x0, top, x1, bottom = zip(*(piece.box for piece in run))
        columns = max((piece.columns for piece in run), key=len)  # those of the others are fewer, if merged
        # any piece may be of another table: one that cannot be told, as a single row or a band, or the first with merged cells, leaves it unknown
        told = None not in [piece.apart for piece in run] and len(first.columns) == len(columns)
        apart = any(piece.apart for piece in run) if told else None
        below = max(run, key=lambda piece: piece.box[3]).below
        whole.append(Piece((min(x0), min(top), max(x1), max(bottom)), columns, None, True, apart, False, first.above, below))
    return sorted(whole, key=_place)


def _runs(found: list[Piece], words: list[dict]) -> list[list[Piece]]:
    """The pieces, given from the top, with those parted only by double lines together."""
    runs: list[list[Piece]] = []
    for piece in found:
        near = [run for run in runs if _is_parted(run, piece, words)]
        joined = sorted([piece, *(one for run in near for one in run)], key=_place)
        runs = [run for run in runs if run not in near] + [joined]
    parted = []
    for run in runs:
        while len(run) > 1 and _is_band(run[-1]):  # nothing under it: a note, not a band between two pieces
            parted.append([run.pop()])
        parted.append(run)
    return parted


def _is_parted(run: list[Piece], under: Piece, words: list[dict]) -> bool:
    """Whether only the inside of a double line is between some piece of a run and one under it, with the same columns or with some
    of them merged. One of a single column counts only after another: over a whole table it is a title."""
    others = [piece.columns for piece in run if not _is_band(piece)]
    if _is_band(under):
        fits = any(_all_on(under.columns, columns) for columns in others)
    else:
        fits = any(_same_columns(under.columns, columns) or _is_merged(under.columns, columns) or _is_merged(columns, under.columns) for columns in others)
    return fits and any(_is_near(over, under, words) for over in run)


def _is_near(over: Piece, under: Piece, words: list[dict]) -> bool:
    gap = (max(over.box[0], under.box[0]), over.box[3], min(over.box[2], under.box[2]), under.box[1])
    return (
        gap[0] < gap[2]
        and 0 <= round(gap[3] - gap[1], 3) <= _THIN
        and not any(_is_of(word, gap) and not _is_of(word, over.box) and not _is_of(word, under.box) for word in words)
    )


def _is_band(piece: Piece) -> bool:
    return len(piece.columns) <= TABLE_COLUMNS


def _same_columns(some: tuple[float, ...], others: tuple[float, ...]) -> bool:
    return len(some) == len(others) and all(abs(one - other) <= _SAME_COLUMN for one, other in zip(some, others))


def _is_merged(some: tuple[float, ...], table: tuple[float, ...]) -> bool:
    """Whether the first borders may be those of rows of a table with the others, with some cells merged: fewer, but of more than one
    column."""
    return TABLE_COLUMNS < len(some) < len(table) and _all_on(some, table)


def _all_on(some: tuple[float, ...], others: tuple[float, ...]) -> bool:
    return all(any(abs(one - other) <= _SAME_COLUMN for other in others) for one in some)


def may_go_on(piece: Piece) -> bool:
    """Whether the first piece of a page may go on from the page before."""
    return piece.above <= _BETWEEN


def goes_on(piece: Piece, before: Piece | Begun) -> bool:
    """Whether the first piece of a page goes on from the last of the page before."""
    return (
        may_go_on(piece)
        and before.below <= _BETWEEN
        and _same_columns(piece.columns, before.columns)
    )


def unknown_before(piece: Piece) -> Begun:
    """What stands for a page that tells nothing of the headings of a piece taken as going on from it: one that cannot be read, or
    one with the table whose last rows, with merged cells, the piece may be."""
    return Begun(piece.columns, 0, None, False, False, ())


def is_merged(piece: Piece, table: tuple[float, ...]) -> bool:
    """Whether the first piece of a page may be the last rows of a table with these vertical borders, with some cells merged: it has
    fewer columns, but not one alone, and each border on one of the table."""
    return may_go_on(piece) and _is_merged(piece.columns, table)


def depends(piece: Piece, before: list[Piece]) -> bool:
    """Whether what is made of the first piece of a page may change with the page before, that has these pieces."""
    if not before:
        return False
    if goes_on(piece, before[-1]) or is_merged(piece, _last_columns(before)):
        return True
    return len(before) == 1 and may_go_on(before[0]) and len(piece.columns) > TABLE_COLUMNS  # it may hand over a table before it


def headed(found: list[Piece], before: Begun | None) -> tuple[list[Rebuilt], Begun | None]:
    """The tables to rebuild among the pieces of a page, given what the page before leaves, and what this one leaves to the next.

    Of a table that goes on, the first row is the headings only when the file tells so: it may be a row like the others. A single row
    is one left over only when a table came before: a ruled footer and the ruled header after it are text. Last rows with merged
    cells are of a table whose headings have other columns: those of the rows are unknown."""
    rebuilt = []
    has_table = any(piece.is_table for piece in found)
    table = _last_columns(found)
    if before and len(found) == 1 and (is_merged(found[0], before.table) or not has_table and goes_on(found[0], before)):
        table = before.table if found[0].below <= _BETWEEN else ()
    for piece in found:
        begun = None
        if before and goes_on(piece, before):
            begun = before
        elif before and is_merged(piece, before.table):
            begun = unknown_before(piece)
        after_table = bool(begun and begun.after_table)
        rows = piece.rows
        if rows and (not begun or piece.apart_whole or rows[0] == begun.first):
            headings, body = rows[0], rows[1:]
            left = Begun(piece.columns, piece.below, headings, bool(piece.apart or begun and begun.set_apart), has_table or after_table, table)
        else:
            first, set_apart = (begun.first, begun.set_apart) if begun else (None, False)
            if piece.apart or not rows and piece.apart is None:  # a value in bold, or headings; left as text, it may be another table
                set_apart = False  # the first row is still compared with those of the pages after, but not repeated
            headings, body = first if first and set_apart else ("",) * (len(piece.columns) - 1), rows
            left = Begun(piece.columns, piece.below, first, set_apart, has_table or after_table, table)
        if rows and len(rows[0]) >= TABLE_COLUMNS and (after_table or len(rows) >= TABLE_ROWS):
            rebuilt.append((piece, headings, body))
        before = None  # only the first goes on
    return rebuilt, left if found else None


def loses(page: Any, found: list[Piece], words: list[dict], *, after_table: bool, before: Begun | None) -> str:
    """What the text of a page, with these pieces, would lose, for the choice of the Reading, or nothing; `words` are its words and
    the marks of its symbol fonts, `after_table` whether some page before has a table, and `before` what the last one leaves."""
    # a single row that may be left over from a table before: looked at when every table asks for the model, so not to be lost in silence
    left_over = after_table and found and not found[0].is_table and len(found[0].columns) > TABLE_COLUMNS and may_go_on(found[0])
    if any(piece.is_table and piece.rows is None for piece in found) or left_over and (found[0].rows is None or found[0].parted):
        return "a table that its text cannot rebuild"
    if found and before and is_merged(found[0], before.table):
        return "a table that its text cannot rebuild"
    if after_table and _has_open_row(page, found, words):
        return "a table that its text cannot rebuild"
    for table in [*(found[:1] if left_over else []), *_tables(found)]:
        _, top, _, bottom = table.box
        if any(top <= _middle(word) <= bottom and not _is_of(word, table.box) for word in words) or any(
            min(bottom, other.box[3]) - max(top, other.box[1]) > _SLACK for other in found if other is not table
        ):
            return "words beside a table"
    return ""


def _last_columns(found: list[Piece]) -> tuple[float, ...]:
    """The vertical borders of the last table of a page, or nothing: also when the lines under it part it from the page after."""
    last = next((piece for piece in reversed(found) if piece.is_table), None)
    return last.columns if last and last.below <= _BETWEEN else ()


def _has_open_row(page: Any, found: list[Piece], words: list[dict]) -> bool:
    """Whether the page begins with a ruled row that `find_tables` does not give, as one with no border above: upright lines of no
    piece, with words between them. Two with nothing at their sides are a frame, or a single column, which is no table."""
    upright = []
    for shape in (*page.rects, *page.lines, *page.curves):
        if shape["object_type"] == "rect" and all(_is_inside(_box(word), _box(shape), _SLACK) for word in words):
            continue  # the background of the page
        for side in _sides(shape):
            if side[2] - side[0] <= _SLACK and side[3] - side[1] > _JOINED and not any(_is_inside(side, piece.box, _JOINED) for piece in found):
                upright.append(side)
    for word in words:
        beside = [side for side in upright if side[1] <= _middle(word) <= side[3]]
        if not beside:
            continue
        top, bottom = max(side[1] for side in beside), min(side[3] for side in beside)  # the height they share
        left, right = min(side[0] for side in beside), max(side[2] for side in beside)
        across = [(other["x0"] + other["x1"]) / 2 for other in words if top <= _middle(other) <= bottom]
        inner = any(left + _JOINED < side[0] < right - _JOINED for side in beside)
        if (
            any(left < at < right for at in across)
            and (inner or not all(left < at < right for at in across))
            and len(lines([other for other in words if _middle(other) < top])) <= _BETWEEN
        ):
            return True
    return False


def rest(found: list[Piece], words: list[dict]) -> list[dict]:
    """The words that are of no table that can be rebuilt."""
    tables = _tables(found)
    return [word for word in words if not any(_is_of(word, table.box) for table in tables)]


def _tables(found: list[Piece]) -> list[Piece]:
    """The tables, for the choice of the Reading, that can be rebuilt: a single row is none, though it may go on from the page before."""
    return [piece for piece in found if piece.is_table and piece.rows is not None]


def text(page: Any, rebuilt: list[Rebuilt]) -> str:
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


def _rows(
    page: Any, table: Any, words: list[dict], in_columns: Callable[[list[dict]], bool]
) -> tuple[tuple[str, ...], ...] | None:
    """What each cell says, or None when it cannot be told for certain."""
    grid = [row.cells for row in table.rows]
    if not _is_whole(grid, table.bbox) or _has_drawing(page, table):
        return None
    held: dict[Box, list[dict]] = {cell: [] for row in grid for cell in row}
    for word in words:
        if not _is_of(word, table.bbox):
            continue
        cell = next((cell for cell in held if _is_in(word, cell)), None)
        if cell is None:
            return None
        held[cell].append(word)
    if not any(held.values()):
        return None
    strips = [(row, row[0][3] - row[0][1]) for row in grid] + [(column, column[0][2] - column[0][0]) for column in zip(*grid)]
    if any(size <= _THIN and not any(held[cell] for cell in strip) for strip, size in strips):  # the first would be the headings
        return None
    if any(in_columns([word for cell in column for word in held[cell]]) for column in zip(*grid)):  # with no line between them
        return None
    rows = []
    for row in grid:
        written = [lines(held[cell]) for cell in row]
        if sum(len(cell) > 1 for cell in written) > 1:  # they may be rows with no line between them
            return None
        rows.append(tuple(_joined(cell) for cell in written))
    return tuple(rows)


def _apart(table: Any, words: list[dict]) -> tuple[bool | None, bool]:
    """Whether the first row is set apart, and whether whole. In a column that can tell, with words both in the first row and under it,
    none of the fonts of the first is under it. The names of the rows are often in bold, so the first column counts only beside a
    single other that can tell, which may be one value in bold. None when the first row cannot be told for certain, or no column can
    tell. It is asked of a table left alone too: under the first row, what is not in a cell of one column is passed over."""
    box = table.bbox
    first, *under = [row.cells for row in table.rows]
    if first[0] is None or not _is_whole([first], (*box[:3], first[0][3])):
        return None, False
    inside = [word for word in words if _is_of(word, box)]
    held = [[word for word in inside if _is_in(word, cell)] for cell in first]
    if sum(map(len, held)) < sum(_middle(word) < first[0][3] for word in inside):
        return None, False
    if sum(len(lines(cell)) > 1 for cell in held) > 1:  # it may be several rows
        return None, False
    apart: list[bool | None] = []  # None: the column cannot tell
    for column in range(len(first)):
        cells = [row[column] for row in under if row[column] and abs(row[column][2] - first[column][2]) <= _SLACK]
        fonts, others = _fonts(held[column]), _fonts([word for word in inside if any(_is_in(word, cell) for cell in cells)])
        shared = any(name == other and abs(size - its) < _SAME_SIZE for name, size in fonts for other, its in others)
        apart.append(not shared if fonts and others else None)
    told = [one for one in apart[1:] if one is not None]
    if not told:
        return None, False
    return any(told), all(told) and (len(told) > 1 or not held[0] or bool(apart[0]))


def _fonts(words: list[dict]) -> set[tuple[str, float]]:
    """The name and the size of each font of the words."""
    return {(_SUBSET.sub("", str(char["fontname"])), char["size"]) for word in words for char in word["chars"]}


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


def _is_in(word: dict, cell: Box) -> bool:
    """Whether the word is of the cell for certain."""
    return _has_middle(cell, word) and _is_inside(_box(word), cell, _SLACK) and not any(_is_turned(char) for char in word["chars"])


def _middle(word: dict) -> float:
    return (word["top"] + word["bottom"]) / 2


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
