"""Draws a Markdown text as a PDF or a DOCX, in memory (ADR-0019).

The only module that knows the libraries that read Markdown and write documents, imported when first
used. The text comes from a model, that may have read hostile content: nothing it names is opened, and
what is not drawn is written as text, never left out.
"""

from __future__ import annotations

import io
import re
import threading
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache, partial
from itertools import groupby
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from iris.schemas.text import invisible, visible_only

LANGUAGE = "it-IT"
LONGEST_TITLE = 255  # characters: more, a DOCX cannot hold
DEEPEST = 8  # levels that are indented: what is deeper keeps the indent of the last
MOST_COLUMNS = 63  # that Word opens
MARGIN = 57  # points: 20 mm
PAGE_WIDTH = 595 - 2 * MARGIN  # points of an A4 page that hold text
PAGE_HEIGHT = 841 - 2 * MARGIN
STEP = 22  # points of indent for each level
_NESTING = 10_000  # over the limit of the reader the text would vanish; over that of Python it is an error
_LINE_END = re.compile(r"\r\n?")  # as the reader sees them

_HEADING_SIZES = {"h1": 20, "h2": 16, "h3": 13.5, "h4": 12, "h5": 11, "h6": 10}  # points, in a PDF
_FIRST_LINES = 3  # of a block of code, or of a row that is cut, that stay with the heading above
_HIGHEST_HEADER = 250  # points: a header of a table higher than this is not repeated on each page

# ReportLab reads again, at each page, all that is left of a paragraph: in one of 200,000 characters it takes minutes.
_LONG = 300  # characters after which a paragraph is cut at the next hard break, where nobody sees it
_ENDLESS = 10_000  # and at the next space, though it leaves a short line: far more than any real paragraph has

_FONTS = Path(__file__).parent.parent / "fonts"
_SANS, _BOLD, _OBLIQUE, _BOLD_OBLIQUE = "DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique", "DejaVuSans-BoldOblique"
_MONO = "DejaVuSansMono"
_lock = threading.Lock()  # ReportLab keeps its fonts for the whole process


class NotDrawable(Exception):
    """The document cannot be made; the message may be shown."""


@dataclass(frozen=True)
class _Run:
    """Text of one look. A line feed is a new line in the same paragraph."""

    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False


@dataclass(eq=False)
class _List:
    start: int | None  # None: not numbered
    delimiter: str
    level: int  # lists around it
    items: int = 0


@dataclass(frozen=True)
class _Marker:
    """What stands before an item of a list."""

    of: _List
    text: str


@dataclass
class _Block:
    kind: str  # text, heading, code, rule or table
    depth: int  # lists and quotes around it
    quoted: bool
    runs: list[_Run] = field(default_factory=list)
    marker: _Marker | None = None
    level: int = 0  # of a heading
    introduces: bool = False  # what follows: a page does not end between the two
    rows: list[list[list[_Run]]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(run.text for run in self.runs)


def typeset(markdown: str, format: str, title: str) -> bytes:
    """The document, "pdf" or "docx"; `title` is for its properties, when no heading gives one."""
    try:
        blocks = _Reader(markdown).blocks
        _refuse_invisible(blocks)
        return {"pdf": _pdf, "docx": _docx}[format](blocks, _title(blocks, title))
    except NotDrawable:
        raise
    except RecursionError:
        raise NotDrawable("the text has too many levels, one inside the other") from None
    except Exception:  # each library has errors of its own, whose text may hold a path
        raise NotDrawable("the document cannot be laid out") from None


def _title(blocks: list[_Block], otherwise: str) -> str:
    headings = (" ".join(block.text.split()) for block in blocks if block.kind == "heading")
    return (next(filter(None, headings), "") or visible_only(otherwise))[:LONGEST_TITLE]


def _drawn(blocks: list[_Block]) -> Iterator[_Run]:
    for block in blocks:
        yield from block.runs
        for row in block.rows:
            for cell in row:
                yield from cell


def _indent(block: _Block) -> int:
    return STEP * min(block.depth, DEEPEST)


def _refuse_invisible(blocks: list[_Block]) -> None:
    for run in _drawn(blocks):
        code = invisible(run.text)
        if code is not None:
            raise NotDrawable(f"the text holds the invisible character {code}")


class _Reader:
    """Turns the Markdown into a flat list of blocks, that both formats draw."""

    def __init__(self, markdown: str) -> None:
        from markdown_it import MarkdownIt

        reader = MarkdownIt("commonmark", {"html": False, "maxNesting": _NESTING})
        reader.enable("table").disable("reference")  # a definition stays as text
        reader.normalizeLink = reader.normalizeLinkText = lambda url: url  # addresses as they are written
        reader.validateLink = lambda url: True  # of any kind: none is ever opened, nor made active
        self.blocks: list[_Block] = []
        self._reader = reader
        self._lines = _LINE_END.sub("\n", markdown).split("\n")
        self._around: list[_List | None] = []  # None: a quote
        self._marker: _Marker | None = None  # waits for the first block of its item
        self._level = 0  # of the heading being read
        self._rows: list[list[list[_Run]]] | None = None  # of the table being read
        self._row_line = 0  # of the Markdown, where the row being read is
        for token in reader.parse(markdown):
            self._read(token)

    def _read(self, token: Any) -> None:
        match token.type:
            case "blockquote_open":
                self._marker_alone()
                self._around.append(None)
            case "bullet_list_open" | "ordered_list_open":
                self._marker_alone()
                start = int(token.attrs.get("start", 1)) if token.type == "ordered_list_open" else None
                level = sum(around is not None for around in self._around)
                self._around.append(_List(start, token.markup, level))
            case "blockquote_close" | "bullet_list_close" | "ordered_list_close":
                self._around.pop()
            case "list_item_open":
                of = self._around[-1]
                text = "•◦▪"[of.level % 3] if of.start is None else f"{of.start + of.items}{of.delimiter}"
                of.items += 1
                self._marker = _Marker(of, text)
            case "list_item_close":
                self._marker_alone(empty=True)
            case "heading_open":
                self._level = int(token.tag[1:])
            case "heading_close":
                self._level = 0
            case "table_open":
                self._marker_alone()
                self._rows = []
            case "tr_open":
                self._rows.append([])
                self._row_line = token.map[0]
            case "tr_close":
                self._keep_cells_beyond()
            case "table_close":
                self._add_table()
            case "inline" if self._rows is not None:
                self._rows[-1].append(list(_runs(token.children)))
            case "inline":
                self._add_text(list(_runs(token.children)))
            case "fence" | "code_block":
                self._add_text([_Run(token.info, italic=True)], introduces=True)  # the name of the language
                self._marker_alone()
                self._add("code", runs=[_Run(token.content.removesuffix("\n"), code=True)])
            case "hr":
                self._marker_alone()
                self._add("rule")
            case _:
                self._add_text([_Run(token.content)])

    def _add(self, kind: str, **what: Any) -> None:
        self.blocks.append(_Block(kind, len(self._around), None in self._around, marker=self._marker, **what))
        self._marker = None

    def _add_text(self, runs: list[_Run], introduces: bool = False) -> None:
        if any(run.text for run in runs):
            kind = "heading" if self._level else "text"
            self._add(kind, runs=runs, level=self._level, introduces=introduces or self._level > 0)

    def _marker_alone(self, empty: bool = False) -> None:
        """An item that does not begin with text has its marker on a line of its own."""
        if self._marker is not None:
            self._add("text", introduces=not empty)

    def _keep_cells_beyond(self) -> None:
        """The reader drops the cells beyond the header: they are joined to the last of the row."""
        from markdown_it.rules_block.table import escapedSplit

        row, width = self._rows[-1], len(self._rows[0])
        quotes = self._around.count(None)
        line = re.sub(rf"^(?:\s*>){{{quotes}}}", "", self._lines[self._row_line]).strip()
        cells = escapedSplit(line)
        if cells[0] == "":
            del cells[0]
        if len(self._rows) > 1 and any(cell.strip() for cell in cells[width:]):
            joined = " | ".join(cell.strip() for cell in cells[width - 1 :] if cell.strip())
            row[-1] = list(_runs(self._reader.parseInline(joined)[0].children))

    def _add_table(self) -> None:
        rows, self._rows = self._rows, None
        if len(rows[0]) <= MOST_COLUMNS:
            self._add("table", rows=rows)
            return
        for row in rows:
            self._add_text([run for at, cell in enumerate(row) for run in ([_Run(" | ")] if at else []) + cell])


def _runs(tokens: list[Any], bold: int = 0, italic: int = 0) -> Iterator[_Run]:
    """The text of a paragraph. A link is written with its address, an image as its description."""
    shown = ""  # by the link being read
    link: dict[str, Any] = {}
    for token in tokens:
        found: list[_Run]
        look = {"bold": bold > 0, "italic": italic > 0}
        match token.type:
            case "strong_open" | "strong_close":
                bold += token.nesting
                continue
            case "em_open" | "em_close":
                italic += token.nesting
                continue
            case "link_open":
                shown, link = "", token.attrs
                continue
            case "link_close":
                found = [_Run(_address(shown, link), **look)]
            case "image":
                title = f' "{token.attrs["title"]}"' if token.attrs.get("title") else ""
                found = list(_runs(token.children or [], bold, italic))
                if not any(run.text.strip() for run in found):  # no description
                    found = [_Run(token.attrs["src"], **look)]
                found.append(_Run(title, **look))
            case "softbreak":
                found = [_Run(" ", **look)]
            case "hardbreak":
                found = [_Run("\n", **look)]
            case _:
                found = [_Run(token.content, code=token.type == "code_inline", **look)]
        for run in found:
            shown += run.text
            yield run


def _address(shown: str, link: dict[str, Any]) -> str:
    """What to write after the text of a link: its address, unless it is that text, and its title."""
    address, title = link["href"], link.get("title")
    parts = [] if shown in (address, address.removeprefix("mailto:")) else [address]
    if title:
        parts.append(f'"{title}"')
    what = " ".join(parts)
    return f" ({what})" if what and shown.strip() else what


# --- PDF


def _pdf(blocks: list[_Block], title: str) -> bytes:
    with _lock:
        _register_fonts()
        for run in _drawn(blocks):
            _refuse_missing(run)
        return _draw_pdf(blocks, title)


def _register_fonts() -> None:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for name in (_SANS, _BOLD, _OBLIQUE, _BOLD_OBLIQUE, _MONO):
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(_FONTS / f"{name}.ttf")))


@lru_cache(maxsize=10_000)
def _font(char: str, wanted: str) -> str | None:
    """The font that has the character: the one wanted, else the plain one."""
    from reportlab.pdfbase.pdfmetrics import getFont

    if char in "\n\t":  # not characters to draw
        return wanted
    return next((name for name in (wanted, _SANS) if ord(char) in getFont(name).face.charToGlyph), None)


def _wanted_font(run: _Run) -> str:
    if run.code:
        return _MONO
    return {(0, 0): _SANS, (1, 0): _BOLD, (0, 1): _OBLIQUE, (1, 1): _BOLD_OBLIQUE}[run.bold, run.italic]


def _refuse_missing(run: _Run) -> None:
    """ReportLab would write another character in silence, or the word reversed."""
    for char in run.text:
        if (
            ord(char) > 0xFFFF
            or unicodedata.bidirectional(char) in ("R", "AL")
            or _font(char, _wanted_font(run)) is None
        ):
            raise NotDrawable(f"a PDF cannot hold the character {char} (U+{ord(char):04X}); a docx can")


def _markup(runs: Iterable[_Run], bold: bool = False) -> str:
    """The only place that writes the markup of ReportLab: what comes from the text is escaped."""
    parts = []
    for run in runs:
        wanted = _wanted_font(replace(run, bold=run.bold or bold))
        for font, chars in groupby(run.text, key=partial(_font, wanted=wanted)):
            parts.append(f'<font name="{font}">{escape("".join(chars))}</font>')
    return "".join(parts).replace("\n", "<br/>")


def _draw_pdf(blocks: list[_Block], title: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Spacer
    from reportlab.platypus.flowables import CallerMacro

    def number(canvas: Any, document: Any) -> None:
        canvas.setFont(_SANS, 8)
        canvas.drawCentredString(A4[0] / 2, MARGIN / 2, str(canvas.getPageNumber()))

    out = io.BytesIO()
    side = MARGIN - 6  # the frame of the page adds 6 points
    document = SimpleDocTemplate(
        out, pagesize=A4, leftMargin=side, rightMargin=side, topMargin=side, bottomMargin=side,
        title=title, author="", subject="", creator="", lang=LANGUAGE,
    )  # fmt: skip
    document.keepTogetherClass = _group_class()
    drawing = _PdfDrawing()
    parts = [part for block in blocks for part in drawing.parts(block)]
    if parts and isinstance(parts[-1], Spacer):  # after a table that fills its page it would take one more
        parts.pop()
    end = CallerMacro()  # with nothing after it, a last heading taller than a page would be tried for ever
    end.frameAction = lambda frame: None  # what has one asks for no room: at the foot of a page it would take one more
    document.build([*parts, end], number, number)
    return out.getvalue()


@lru_cache(maxsize=1)
def _table_class() -> type:
    """A table that cuts a row in two only when no page can hold it, or not under its heading: `cut` says so.

    ReportLab alone cuts any row that is last in its page, with the header written again above it.
    """
    from reportlab.platypus import Table

    class Splitting(Table):
        cut = False

        def split(self, width: float, height: float) -> list[Any]:
            self._calc(width, height)
            header = sum(self._rowHeights[: self.repeatRows])
            room = height
            over = next((row for row in self._rowHeights if (room := room - row) < 0), 0)
            self.splitInRow = int(self.cut or header + over > PAGE_HEIGHT)
            self.splitByRow = 1 - self.splitInRow
            return super().split(width, height)

    return Splitting


@lru_cache(maxsize=1)
def _group_class() -> type:
    """What introduces something with the beginning of it, where ReportLab wants room for the whole of it.

    The last part may have `beginnings`, that are only measured: the first is what should stay with
    the parts before it, the second what is enough when no page can hold those and the first.
    """
    from reportlab.platypus import KeepTogether

    class Group(KeepTogether):
        def wrap(self, width: float, height: float) -> tuple[float, float]:
            parts = self._content
            *before, last = parts
            for at, beginning in enumerate(getattr(last, "beginnings", [last])):
                self._content = [*before, beginning]
                size = super().wrap(width, height)
                if self._H <= PAGE_HEIGHT:
                    last.cut = at > 0
                    break
            self._content = parts
            return size

    return Group


class _PdfDrawing:
    """Turns each block into what ReportLab lays out."""

    def __init__(self) -> None:
        self._styles: dict[tuple, Any] = {}
        self._headings: list[int] = []  # levels of the headings the next one may be under
        self._bookmarks = 0
        self._introduced = False  # the next block, by the last one drawn

    def parts(self, block: _Block) -> list[Any]:
        from reportlab.platypus import HRFlowable, Paragraph, XPreformatted

        indent = _indent(block)
        introduced, self._introduced = self._introduced, block.introduces
        match block.kind:
            case "rule":
                width = PAGE_WIDTH - indent
                return [HRFlowable(width, color="#999999", spaceBefore=10, spaceAfter=10, hAlign="RIGHT")]
            case "table":
                return self._table(block.rows, PAGE_WIDTH - indent, introduced)
            case "code":
                style = self._style("code", indent)
                room = PAGE_WIDTH - indent - 2 * style.borderPadding
                lines = [
                    _markup([_Run(line, code=True)])
                    for line in _wrapped(block.text.expandtabs(4), room, style.fontSize)
                ]
                code = XPreformatted("\n".join(lines), style)
                # As many lines, but not those: ReportLab does not measure the empty ones at the end.
                code.beginnings = [XPreformatted("\n".join(["x"] * min(len(lines), _FIRST_LINES)), style)]
                return [code]
        name = f"h{block.level}" if block.level else "item" if block.marker else "text"
        style = self._style(name, indent, block.quoted)
        parts = self._bookmark(block, style.spaceBefore)
        pieces = _pieces(block.runs)
        for at, piece in enumerate(pieces):
            first, last = at == 0, at == len(pieces) - 1
            look = style
            if not (first and last):
                before, after = style.spaceBefore if first else 0, style.spaceAfter if last else 0
                keep = style.keepWithNext if last else 0
                look = style.clone(style.name, spaceBefore=before, spaceAfter=after, keepWithNext=keep)
            marker = block.marker.text if block.marker and first else None
            parts.append(Paragraph(_markup(piece, bold=block.level > 0) or "&nbsp;", look, bulletText=marker))
        if block.introduces:
            parts[-1].keepWithNext = 1
        return parts

    def _bookmark(self, block: _Block, space: float) -> list[Any]:
        """Put just before a heading, so that it stays one when the heading goes over two pages."""
        from reportlab.platypus.flowables import CallerMacro

        title = " ".join(block.text.split())
        if block.kind != "heading" or not title:
            return []
        while self._headings and self._headings[-1] >= block.level:
            self._headings.pop()
        depth = len(self._headings)  # not the level: the outline accepts no gaps
        self._headings.append(block.level)
        self._bookmarks += 1
        key = str(self._bookmarks)

        def draw(part: Any) -> None:
            part.canv.bookmarkHorizontal(key, 0, 0)
            part.canv.addOutlineEntry(title, key, depth)

        bookmark = CallerMacro(draw)
        bookmark.keepWithNext = 1
        bookmark.spaceBefore = space  # what tells whether all of it fits in the page
        bookmark._ZEROSIZE = bookmark._SPACETRANSFER = True  # nothing changes for what comes after it
        return [bookmark]

    def _table(self, rows: list[list[list[_Run]]], width: float, introduced: bool) -> list[Any]:
        from reportlab.platypus import Paragraph, Spacer

        column = width / len(rows[0])
        padding = min(4, column / 8)
        size = min(9, (column - 2 * padding) / 1.2)  # a character is never wider than its cell
        style = self._style("cell", size=size)
        look = [
            ("GRID", (0, 0), (-1, -1), 0.5, "#bbbbbb"),
            ("BACKGROUND", (0, 0), (-1, 0), "#eeeeee"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), padding),
            ("RIGHTPADDING", (0, 0), (-1, -1), padding),
        ]
        cells = [[Paragraph(_markup(cell, bold=at == 0), style) for cell in row] for at, row in enumerate(rows)]
        widths = [column] * len(rows[0])
        header = _table_class()(cells[:1], widths, style=look).wrap(width, 0)[1]
        repeated = 1 if header < _HIGHEST_HEADER else 0
        table = _table_class()(cells, widths, style=look, repeatRows=repeated, hAlign="RIGHT")
        least = header * repeated + _FIRST_LINES * style.leading + 6  # the padding above and below a cell
        table.beginnings = [_table_class()(cells[:2], widths, style=look), Spacer(1, least)]
        space = Spacer(1, 4)
        space.keepWithNext = int(introduced)
        return [space, table, Spacer(1, 10)]

    def _style(self, name: str, indent: float = 0, quoted: bool = False, size: float = 10) -> Any:
        from reportlab.lib.styles import ParagraphStyle

        key = (name, indent, quoted, size)
        if key not in self._styles:
            look: dict[str, Any] = {"spaceBefore": 6, "spaceAfter": 6}
            if name in _HEADING_SIZES:
                size = _HEADING_SIZES[name]
                look = {"spaceBefore": size, "spaceAfter": size / 3}
            elif name == "item":
                look = {"spaceBefore": 2, "spaceAfter": 2}
            elif name == "cell":
                look = {}
            elif name == "code":
                size = 9
                look = {"spaceBefore": 10, "spaceAfter": 14, "backColor": "#f4f4f4", "borderPadding": 5}
                look["rightIndent"] = 5  # the padding is drawn outside the text
                indent += 5
            self._styles[key] = ParagraphStyle(
                f"{name}-{len(self._styles)}", fontName=_SANS, fontSize=size, leading=size * 1.4,
                leftIndent=indent, bulletIndent=indent - STEP, bulletFontName=_SANS, bulletFontSize=10,
                textColor="#555555" if quoted else "#000000", keepWithNext=int(name in _HEADING_SIZES), **look,
            )  # fmt: skip
        return self._styles[key]


def _pieces(runs: list[_Run]) -> list[list[_Run]]:
    """The paragraph in parts to draw one under the other; one alone, unless it is long."""
    pieces: list[list[_Run]] = [[]]
    size = 0  # of the last piece
    for run in runs:
        start = 0
        for at, char in enumerate(run.text, 1):
            size += 1
            if (
                (char == "\n" and size >= _LONG)
                or (char == " " and size >= _ENDLESS)
                or size == 2 * _ENDLESS  # no space at all: such a word is broken at the end of each line anyway
            ):
                pieces[-1].append(replace(run, text=run.text[start:at]))
                pieces.append([])
                start, size = at, 0
        if start < len(run.text):
            pieces[-1].append(replace(run, text=run.text[start:]))
    return pieces if size or len(pieces) == 1 else pieces[:-1]


def _wrapped(text: str, room: float, size: float) -> Iterator[str]:
    """The lines of a block of code, those wider than the page cut where it ends."""
    from reportlab.pdfbase.pdfmetrics import stringWidth

    widths = {char: stringWidth(char, _font(char, _MONO), size) for char in set(text) - {"\n"}}
    for line in text.split("\n"):
        start, used = 0, 0.0
        for at, char in enumerate(line):
            used += widths[char]
            if used > room:
                yield line[start:at]
                start, used = at, widths[char]
        yield line[start:]


# --- DOCX


def _docx(blocks: list[_Block], title: str) -> bytes:
    import docx

    document = docx.Document()
    _set_up(document, title)
    drawing = _DocxDrawing(document)
    for block in blocks:
        drawing.add(block)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def _set_up(document: Any, title: str) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt

    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Pt(MARGIN)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    number = _element("w:r", _element("w:t"))  # written again by who opens the document
    number.text = "1"
    footer._p.append(_element("w:fldSimple", number, instr="PAGE"))
    for lang in document.styles.element.iter(qn("w:lang")):
        lang.set(qn("w:val"), LANGUAGE)
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # the library writes it as UTC
    properties = document.core_properties
    properties.title, properties.language = title, LANGUAGE
    properties.author = properties.comments = properties.last_modified_by = ""
    properties.created = properties.modified = now


def _element(tag: str, *children: Any, **attributes: Any) -> Any:
    """An element of the format, for what the library has no name of its own."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    element = OxmlElement(tag)
    for name, value in attributes.items():
        element.set(qn(f"w:{name}"), str(value))
    element.extend(children)
    return element


class _DocxDrawing:
    """Adds each block at the end of the document."""

    def __init__(self, document: Any) -> None:
        self._body = document._body
        self._end = document.element.body.sectPr  # always the last: the library would look for it at each block
        self._numbering = document.part.numbering_part.element
        self._first_number = self._numbering.num_lst[0]
        self._numbers: dict[_List, int] = {}
        taken = self._numbering.xpath("w:num/@w:numId | w:abstractNum/@w:abstractNumId")  # by the template
        self._free = 1 + max(int(number) for number in taken)

    def add(self, block: _Block) -> None:
        if block.kind == "table":
            self._add_table(block)
            return
        paragraph = self._paragraph()
        if block.level:
            paragraph._p.style = f"Heading{block.level}"
        elif block.kind == "text" and block.quoted:
            paragraph._p.style = "Quote"
        elif block.marker:
            paragraph._p.style = "ListParagraph"
        self._place(paragraph, block)
        _write(paragraph, block.runs)

    def _paragraph(self) -> Any:
        from docx.text.paragraph import Paragraph

        element = _element("w:p")
        self._end.addprevious(element)
        return Paragraph(element, self._body)

    def _place(self, paragraph: Any, block: _Block) -> None:
        from docx.shared import Pt

        properties = paragraph._p.get_or_add_pPr()
        if block.marker:
            numbered = properties.get_or_add_numPr()
            numbered.get_or_add_ilvl().val = min(block.marker.of.level, DEEPEST)
            numbered.get_or_add_numId().val = self._number(block.marker)
        if block.kind == "rule":
            line = _element("w:bottom", val="single", sz=6, space=1, color="999999")
            properties.append(_element("w:pBdr", line))
        if block.kind == "code":
            properties.append(_element("w:shd", val="clear", color="auto", fill="F4F4F4"))
        if block.depth:
            paragraph.paragraph_format.left_indent = Pt(_indent(block))
        if block.marker:
            paragraph.paragraph_format.first_line_indent = Pt(-STEP)

    def _number(self, marker: _Marker) -> int:
        """Each list has a numbering of its own, or Word would go on from the list before."""
        of = marker.of
        if of not in self._numbers:
            number = self._numbers[of] = self._free
            self._free += 1
            form, start = ("bullet", 1) if of.start is None else ("decimal", of.start)
            deepest = min(of.level, DEEPEST)
            levels = [
                _element(
                    "w:lvl",
                    _element("w:start", val=start),
                    _element("w:numFmt", val=form),
                    _element("w:lvlText", val=marker.text if of.start is None else f"%{level + 1}{of.delimiter}"),
                    _element("w:lvlJc", val="left"),
                    ilvl=level,
                )
                for level in range(deepest + 1)
            ]
            kind = _element("w:multiLevelType", val="hybridMultilevel")
            definition = _element("w:abstractNum", kind, *levels, abstractNumId=number)
            self._first_number.addprevious(definition)  # the schema wants every definition before the numbers
            self._numbering.append(_element("w:num", _element("w:abstractNumId", val=number), numId=number))
        return self._numbers[of]

    def _add_table(self, block: _Block) -> None:
        from docx.oxml.table import CT_Tbl
        from docx.shared import Pt
        from docx.table import Table, _Cell

        width = PAGE_WIDTH - _indent(block)
        element = CT_Tbl.new_tbl(len(block.rows), len(block.rows[0]), Pt(width))
        self._end.addprevious(element)
        table = Table(element, self._body)
        element.tblPr.style = "TableGrid"
        table.autofit = False
        if block.depth:
            indent = _element("w:tblInd", w=20 * _indent(block), type="dxa")
            element.tblPr.insert_element_before(indent, "w:tblLayout", "w:tblLook")
        element.tr_lst[0].get_or_add_trPr().append(_element("w:tblHeader"))
        for at, (row, line) in enumerate(zip(block.rows, element.tr_lst)):
            for runs, cell in zip(row, line.tc_lst):  # the cells of the library are found slowly
                _write(_Cell(cell, table).paragraphs[0], runs, bold=at == 0)
        after = self._paragraph()  # or Word would join two tables
        after.paragraph_format.space_after = Pt(0)


def _write(paragraph: Any, runs: Iterable[_Run], bold: bool = False) -> None:
    for run in runs:
        written = paragraph.add_run(run.text)  # a line feed becomes a new line
        if run.bold or bold:
            written.bold = True
        if run.italic:
            written.italic = True
        if run.code:
            written.font.name = "Courier New"
