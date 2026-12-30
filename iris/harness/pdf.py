"""What IRIS needs of a PDF. The only module that knows the libraries that read one."""

from __future__ import annotations

import io
import logging
import math
import re
import threading
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

import pdfplumber
import pypdfium2
import pypdfium2.raw
from pdfplumber.utils import resolve, resolve_and_decode

from iris.harness import pdf_tables
from iris.harness.images import LONGEST, Prepared, encoded
from iris.harness.pdf_tables import Begun, Piece, Rebuilt
from iris.harness.pdf_tables import lines as _lines

DPI = 150
STRIP = 12  # points: an empty strip this wide, between words, parts two columns
COLUMN_LINES = 3  # lines that must have the strip in common: successive on a page, not between two borders of a table
_SAME_PLACE = 3  # points between the starts of two words one under the other
_MARK = re.compile(r"[^\w\s]|o|\(?(?:\d{1,3}|[A-Za-z]|[ivx]{1,5})[.)]")  # what may mark an item of a list
_NUMBER = re.compile(r"[0-9]{1,3}")  # that may count the lines
_DRAWN = "\ufffc"  # stands for a mark of a symbol font, among the words
_SYMBOLS = re.compile(r"dingbats|wingdings|webdings|D050000L", re.IGNORECASE)  # fonts of drawings, not of letters
_GREEK = re.compile(r"(?:.*\+)?Symbol(?:MT|PS)?(?:[,-].*)?", re.IGNORECASE)  # the font of Greek letters and of signs, a code of its own
_GREEK_CODE = {  # as its maker, Adobe, gives it
    **dict(enumerate(" !∀#∃%&∋()∗+,−./0123456789:;<=>?≅ΑΒΧ∆ΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥς\u2126ΞΨΖ[∴]⊥_‾αβχδεφγηιϕκλ\u00b5νοπθρστυϖωξψζ{|}∼", 0x20)),
    **dict(enumerate("€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓◊〈®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪", 0xA0)),
    **dict(enumerate("〉∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭", 0xF1)),
}
_GRID = 100  # points a side at which a page is looked at for images
_T = TypeVar("_T")
_lock = threading.RLock()  # the libraries are not made for several threads

for _name in ("pdfminer", "pdfplumber"):  # they warn of each oddity of a file
    logging.getLogger(_name).setLevel(logging.ERROR)


class BadPdf(Exception):
    """The PDF cannot be read; the message may be shown."""


@dataclass(frozen=True)
class PageLook:
    """What tells how to read a page."""

    text: str
    has_image: bool
    table: bool  # ruled
    columns: bool
    image_share: float  # of its area
    loses: str = ""  # what its text would lose of a page with ruled tables, or with the last row of one, when asked
    left: Begun | None = None  # what its ruled tables leave to the page after, when asked


class Pdf:
    def __init__(self, data: bytes) -> None:
        with _reading():
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                self.count = len(pdf.pages)
                typed = any(_has_typed(page) for page in pdf.pages)
                boxes = [(page.page_obj.mediabox, page.page_obj.cropbox) for page in pdf.pages]
            self._data = _with_typed(data, boxes) if typed else data
        if not self.count:
            raise BadPdf("the PDF is damaged or cannot be read")

    def texts(self, numbers: list[int]) -> Iterator[str]:
        """The text of each page, its ruled tables as Markdown; one that goes on from the page before has its headings."""
        with self._opened() as pdf:
            ruled = _Ruled(pdf)
            for number in numbers:
                rebuilt = ruled.rebuilt(number)
                yield _look_at(pdf, number, lambda page: _text(page, rebuilt))

    def looks(self, numbers: list[int], *, rebuilt: bool = False) -> Iterator[PageLook]:
        """Each page when it is asked: whoever has seen enough stops. With `rebuilt`, a page with ruled tables says what its text
        would lose, and its columns are those of what is outside the tables it can rebuild; so does, after such a page, one that
        begins with what may be the last rows of the table: a row that cannot be rebuilt, has something beside it, has another
        ruled row near it, as a total under a double line, or has no border above it, or, when it directly follows in the file,
        rows with merged cells."""
        after_table, before, last = False, None, 0

        def look(page: Any) -> PageLook:
            nonlocal after_table, before, last
            found = _look(page, rebuilt, after_table, before if page.page_number == last + 1 else None)
            after_table, before, last = after_table or found.table, found.left, page.page_number
            return found

        return self._pages(numbers, look)

    def draw(self, number: int) -> Prepared:
        """The page as an image."""
        with _reading():
            pdf = pypdfium2.PdfDocument(self._data)
            try:
                page = pdf[number - 1]
                scale = min(DPI / 72, LONGEST / max(*page.get_size(), 1))
                return encoded(page.render(scale=scale).to_pil().convert("RGB"), "PNG")
            finally:
                pdf.close()

    def _pages(self, numbers: list[int], look: Callable[[Any], _T]) -> Iterator[_T]:
        """What `look` finds in each page."""
        with self._opened() as pdf:
            for number in numbers:
                yield _look_at(pdf, number, look)

    @contextmanager
    def _opened(self) -> Iterator[Any]:
        with _reading():
            pdf = pdfplumber.open(io.BytesIO(self._data))
            _read_greek(pdf.rsrcmgr)
        try:
            yield pdf
        finally:
            pdf.close()


def _look_at(pdf: Any, number: int, look: Callable[[Any], _T]) -> _T:
    """What `look` finds in a page; one can be damaged in a file that opens."""
    with _reading():
        page = pdf.pages[number - 1]
        found = look(_visible(page))
        page.close()
    return found


class _Ruled:
    """What is ruled in the pages of an open PDF; what a page was found to hold is kept."""

    def __init__(self, pdf: Any) -> None:
        self._pdf = pdf
        self._pieces: dict[int, list[Piece]] = {}
        self._left: dict[int, Begun | None] = {}  # to the page after

    def rebuilt(self, number: int) -> list[Rebuilt]:
        """The tables to rebuild in a page, with their headings and rows."""
        found, self._left[number] = pdf_tables.headed(self._of(number), self._before(number))
        return found

    def _of(self, number: int) -> list[Piece]:
        if number not in self._pieces:
            self._pieces[number] = _look_at(self._pdf, number, lambda page: pdf_tables.pieces(page, _is_drawn, _in_hidden_columns))
        return self._pieces[number]

    def _before(self, number: int) -> Begun | None:
        """What the page before leaves to this one. It looks back a page at a time, as far as the table may have begun."""
        passed: list[int] = []  # the pages before whose own headings, or what they leave, depend on one before them
        begun = None
        while number > 1 and len(found := self._of(number)) and pdf_tables.may_go_on(found[0]):
            if passed and len(found) > 1:  # its last piece, the one that goes on, begins on it
                break
            number -= 1
            if number in self._left:
                begun = self._left[number]
                break
            try:
                last = self._of(number)
            except BadPdf:  # a page that was not asked
                begun = pdf_tables.unknown_before(found[0])
                break
            if not pdf_tables.depends(found[0], last):
                break
            passed.append(number)
        for number in reversed(passed):
            _, begun = pdf_tables.headed(self._of(number), begun)
            self._left[number] = begun
        return begun


def _read_greek(fonts: Any) -> None:
    """Has the characters of Symbol read as they are seen, in the fonts that `fonts` will open."""
    opened = fonts.get_font

    def get_font(objid: object, spec: Any) -> Any:
        if not _GREEK.fullmatch(str(resolve_and_decode(spec.get("BaseFont")))):
            return opened(objid, spec)
        font = opened(objid, _with_greek_code(spec))
        if "to_unichr" not in vars(font):  # one opened before comes back as it was left
            declared = font.to_unichr
            font.to_unichr = lambda code: _greek(declared(code))
        return font

    fonts.get_font = get_font


def _with_greek_code(spec: dict) -> dict:
    """What the file says of a font Symbol, with the font's own code under what the file declares:
    without it a character is taken for the Latin one of the same code, µ for m."""
    encoding, held = resolve(spec.get("Encoding")), resolve(spec.get("FontDescriptor"))
    if resolve_and_decode(spec.get("Subtype")) not in ("Type1", "MMType1", "TrueType"):
        return spec
    if encoding is None and isinstance(held, dict) and "FontFile" in held:  # that font says its code itself
        return spec
    name = type(resolve(spec["BaseFont"]))
    own = [part for code, sign in _GREEK_CODE.items() for part in (code, name(f"uni{ord(sign):04X}"))]
    declared = resolve(encoding.get("Differences")) if isinstance(encoding, dict) else None
    return {**spec, "Encoding": {"Differences": own + (declared or [])}}


def _greek(text: str) -> str:
    """Many programs declare a character of Symbol as its code among the private signs, from U+F000: no one can read it."""
    return "".join(_GREEK_CODE.get(ord(sign) - 0xF000, sign) for sign in text)


@contextmanager
def _reading() -> Iterator[None]:
    with _lock:
        try:
            yield
        except BadPdf:
            raise
        except Exception as error:  # each library has errors of its own, and lets others through
            if "password" in f"{error!r}{error.__cause__!r}".lower():
                raise BadPdf("the PDF is protected by a password") from None
            raise BadPdf("the PDF is damaged or cannot be read") from None


def _has_typed(page: Any) -> bool:
    """Whether something was added over the page: a field of a form, a text box, a stamp; a link shows nothing."""
    listed = resolve(page.page_obj.annots)
    added = [resolve(one) for one in listed] if isinstance(listed, list) else []
    return any(isinstance(one, dict) and resolve_and_decode(one.get("Subtype")) not in ("Link", "Popup") for one in added)


def _with_typed(data: bytes, boxes: list[tuple[Any, Any]]) -> bytes:
    """The PDF with what was added over its pages made part of them, where both libraries see it:
    `pdfplumber` takes no text from it, and `pypdfium2` alone draws no field."""
    pdf = pypdfium2.PdfDocument(data)
    try:
        pdf.init_forms()  # before the pages: it also draws the fields that the file does not say how to draw
        for number, (whole, seen) in enumerate(boxes):
            try:
                page = pdf[number]
                page.set_mediabox(*_ordered(whole))  # one that comes from the pages' parent is not known to it
                page = pdf[number]
            except pypdfium2.PdfiumError:  # a damaged page is an error when it is asked
                continue
            pypdfium2.raw.FPDFPage_Flatten(page, pypdfium2.raw.FLAT_NORMALDISPLAY)
            page.set_mediabox(*_ordered(whole))  # it leaves the crop in its place, and what is out of sight with no sign of it
            page.set_cropbox(*_ordered(seen))
        out = io.BytesIO()
        pdf.save(out)
        return out.getvalue()
    finally:
        pdf.close()


def _visible(page: Any) -> Any:
    """What is seen of a page, which may be cropped, as `draw` shows it."""
    # By hand: of a page that is turned, `page.cropbox` is not where the crop is.
    left, low, right, high = page.page_obj.mediabox = _ordered(page.page_obj.mediabox)  # its contents are placed by it, when first read
    box = _ordered(page.page_obj.cropbox)
    wide, tall = right - left, high - low
    seen = (  # as parts of the page from its top left, within it
        max((box[0] - left) / wide, 0), max((high - box[3]) / tall, 0),
        min((box[2] - left) / wide, 1), min((high - box[1]) / tall, 1),
    )  # fmt: skip
    if seen == (0, 0, 1, 1) or seen[0] >= seen[2] or seen[1] >= seen[3]:
        return page
    for _ in range(page.rotation // 90):  # clockwise
        seen = (1 - seen[3], seen[0], 1 - seen[1], seen[2])
    x, y = page.bbox[:2]
    box = [corner + part * side for part, corner, side in zip(seen, (x, y) * 2, (page.width, page.height) * 2)]
    return page.crop(box, strict=False)  # not strict: a rounding may pass the edge


def _without_marks(page: Any) -> Any:
    return page.filter(lambda thing: not _is_drawn(thing))


def _text(page: Any, rebuilt: list[Rebuilt]) -> str:
    if rebuilt:
        return pdf_tables.text(_without_marks(page), rebuilt)
    return _without_marks(page).extract_text() or ""


def _is_mark(thing: dict) -> bool:
    """Whether it is a character of a symbol font, which has a size of its own beside the text."""
    return thing["object_type"] == "char" and bool(_SYMBOLS.search(str(thing["fontname"])))


def _is_drawn(thing: dict) -> bool:
    """Whether it is a character of a symbol font that comes as the letter or the digit of its code, a tick as 4;
    one the file says the meaning of comes as the symbol it is, and is text. A common sign, as × or •, does not tell:
    it is also what the code of another mark comes as, ❷ as •."""
    return (
        _is_mark(thing)
        and not all("\u2190" <= sign < "\ue000" or "\U00010000" <= sign < "\U000f0000" for sign in thing["text"])  # from the arrows on, but the private signs and the letters among them
    )


def _ordered(box: Any) -> tuple[float, float, float, float]:
    """Left, low, right, high: a PDF may give any two opposite corners."""
    x0, y0, x1, y1 = box
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _look(page: Any, rebuilt: bool, after_table: bool, before: Begun | None) -> PageLook:
    words = page.filter(lambda thing: not _is_mark(thing)).extract_words()
    marks = [{**word, "text": _DRAWN} for word in page.filter(_is_mark).extract_words()]  # not words, but they have their place
    table = any(pdf_tables.is_table(found) for found in page.find_tables())
    loses, left = "", None
    if rebuilt and (table or after_table):
        pieces = pdf_tables.pieces(page, _is_drawn, _in_hidden_columns)
        loses = pdf_tables.loses(page, pieces, [*words, *marks], after_table=after_table, before=before)
        _, left = pdf_tables.headed(pieces, before)
        words, marks = pdf_tables.rest(pieces, words), pdf_tables.rest(pieces, marks)
    return PageLook(
        _without_marks(page).extract_text() or "",
        bool(page.images),
        table,
        _in_columns(words, marks),
        _image_share(page),  # no image touches a table that can be rebuilt
        loses,
        left,
    )


def _image_share(page: Any) -> float:
    """The part of the page under some image: a picture may be stored in strips, or one drawn over another."""
    covered: set[tuple[int, int]] = set()
    left, top = page.bbox[:2]  # a page may not start at 0,0
    for image in page.images:
        across = _points(image["x0"] - left, image["x1"] - left, page.width)
        covered.update((x, y) for y in _points(image["top"] - top, image["bottom"] - top, page.height) for x in across)
    return len(covered) / _GRID**2


def _points(start: float, end: float, side: float) -> range:
    """The middles of the squares of the grid between the two."""
    step = float(side) / _GRID or 1.0
    return range(max(math.ceil(start / step - 0.5), 0), min(math.ceil(end / step - 0.5), _GRID))


def _in_columns(words: list[dict], marks: list[dict], *, successive: bool = True) -> bool:
    """Whether lines have an empty strip in common, with words or marks on both its sides.

    `successive` is for the lines of a page: they have it one after the other, and the numbers of the lines and the marks of a list
    are no column. Without it they are the lines between two borders of a table: others may be between them, as rows with a value
    missing, and whatever comes before the gap may be a value, but a currency of one sign, as €, that `_listed` takes for a mark: it is
    of the amount after it. Under a heading of its own, at two places, or of more signs, as EUR or -€, it is a value too."""
    lines = _lines(words)
    apart = _join(marks, lines)
    open_strips: list[tuple[float, float, int]] = []  # from, to, and how many lines have it
    both = [(line, False) for line in lines] + [(line, True) for line in _lines(apart)]
    both.sort(key=lambda one: one[0][0]["bottom"])  # by the foot of its first word: a tall one, or a mark, may pass the top of the line above
    for line, _ in both:
        line.sort(key=lambda w: w["x0"])
    listed = _listed([line for line, _ in both])
    if successive:
        counted = _counted([line for line, _ in both], listed)
    else:
        counted = set()
        listed &= {id(word) for line, _ in both for word in line if unicodedata.category(word["text"][0]) == "Sc"}
    for line, only_marks in both:
        first = 1 if id(line[0]) in counted else 0  # the first word that may be a cell
        if first < len(line) and id(line[first]) in listed:  # it may stand on a numbered line
            first += 1
        gaps = [(left["x1"], right["x0"]) for left, right in zip(line[first:], line[first + 1:])]
        strips = [(start, end, 1) for start, end in gaps if end - start >= STRIP]
        if only_marks or not successive:  # a dot between two lines does not part them, nor, in a table, a row with its gap elsewhere
            strips += open_strips
        for start, end, count in open_strips:
            for left, right in gaps:
                low, high = max(start, left), min(end, right)
                if high - low >= STRIP:
                    strips.append((low, high, count + 1))
        if any(count >= COLUMN_LINES for _, _, count in strips):
            return True
        open_strips = list({(low, high): (low, high, count) for low, high, count in sorted(strips, key=lambda s: s[2])}.values())
    return False


def _in_hidden_columns(words: list[dict]) -> bool:
    """Whether the words between two borders of a table are in columns with no line between them. The lines with a strip in common
    need not be successive: one with nothing to part, or with its gap elsewhere, may be a row with a value missing, which is where
    the text would lose the column."""
    parted = []
    for line in _lines(words):
        line.sort(key=lambda w: w["x0"])
        if any(right["x0"] - left["x1"] >= STRIP for left, right in zip(line, line[1:])):
            parted += line
    marks = [{**word, "text": _DRAWN} for word in parted if _is_mark(word["chars"][0])]
    return _in_columns([word for word in parted if not _is_mark(word["chars"][0])], marks, successive=False)


def _listed(lines: list[list[dict]]) -> set[int]:
    """The words, by `id`, that are the mark of an item of a list, first in their line or after a number. Their shape is not enough:
    numbers in brackets that do not count, as (120) and (135), are values; and the level of an item moves its mark and its words
    together, while signs at two places before words at one place are two columns, as Si and No, that the text would not tell apart;
    nor has a list a heading over its marks. A numbering, as 1. or a), says in the text what it is, wherever it stands; but it goes on
    from item to item: the same letter on successive items, as (x), is a sign. Signs are compared with signs, and numbers in brackets
    with their like: the number of a title may stand over the marks of a list."""
    found = []  # each with what follows it
    for line in lines:
        place = 1 if _NUMBER.fullmatch(line[0]["text"]) else 0
        if place < len(line) and _MARK.fullmatch(line[place]["text"]):
            found.append((line[place], line[place + 1] if place + 1 < len(line) else None))
    numbers = [(mark, int(digits[0])) for mark, _ in found if (digits := re.findall(r"\(([0-9]+)\)", mark["text"]))]
    alone = {id(mark) for mark, _ in numbers}
    for (one, value), (after, following) in zip(numbers, numbers[1:]):
        if following == value + 1:
            alone -= {id(one), id(after)}
    ticks = {
        id(mark)
        for (one, _), (after, _) in zip(found, found[1:])
        if one["text"] == after["text"] and not re.search(r"[0-9]", one["text"])
        for mark in (one, after)
    }
    signs = [(mark, words["x0"]) for mark, words in found if words and (len(mark["text"]) == 1 or id(mark) in ticks)]
    values = [(mark, words["x0"]) for mark, words in found if words and re.fullmatch(r"\([0-9]+\)", mark["text"])]
    headings = [pair for line in lines for pair in _headings(line)]
    apart = {
        id(mark)
        for alike in (signs, values)
        for mark, words in alike
        for other, others in alike
        if abs(words - others) <= _SAME_PLACE and (mark["x1"] < other["x0"] or other["x1"] < mark["x0"])
    }
    headed = {
        id(mark)
        for mark, words in signs
        for (start, end, bottom), other in headings
        if bottom < mark["bottom"] and start < mark["x1"] and mark["x0"] < end and abs(words - other) <= _SAME_PLACE
    }
    return {id(mark) for mark, _ in found} - alone - apart - headed


def _headings(line: list[dict]) -> Iterator[tuple[tuple[float, float, float], float]]:
    """What in a line may be the heading of a column of signs, as from, to and foot, with the start of each thing after it that is
    set apart: words, not a number, as that of a section before its title, nor a mark."""
    cells: list[list[dict]] = []
    for word in line:
        if cells and word["x0"] - cells[-1][-1]["x1"] < STRIP:
            cells[-1].append(word)
        else:
            cells.append([word])
    for number, cell in enumerate(cells):
        text = " ".join(word["text"] for word in cell)
        if text[0].isalpha() and not _MARK.fullmatch(text) and not any(sign.isdigit() for sign in text):
            for after in cells[number + 1:]:
                yield (cell[0]["x0"], cell[-1]["x1"], cell[0]["bottom"]), after[0]["x0"]


def _counted(lines: list[list[dict]], listed: set[int]) -> set[int]:
    """The words, by `id`, that are the numbers of the lines, as in the margin of a draft: each one more than the one before,
    with words after it. Numbers before other values, or that do not count, are a column of a table; so are years."""
    first = [line[0] for line in lines if _NUMBER.fullmatch(line[0]["text"])]
    before_words = {id(line[0]) for line in lines if _opens_with_words(line[1:], listed)}
    counted: set[int] = set()
    for one, after in zip(first, first[1:]):
        if int(after["text"]) == int(one["text"]) + 1:
            counted |= {id(one), id(after)}
    return counted & before_words


def _opens_with_words(line: list[dict], listed: set[int]) -> bool:
    """Whether its first letter or digit is a letter, whatever signs come before, as « or a dash: a value has a digit there.
    The mark of a list, as 1. or a), is passed over; the same sign in a table is a value. A drawn mark is neither: it may be the tick
    of a table, which the text would lose."""
    if line and line[0]["text"] != _DRAWN and _MARK.fullmatch(line[0]["text"]):
        if id(line[0]) not in listed:
            return False
        line = line[1:]
    first = next((sign for word in line for sign in word["text"] if sign.isalnum() or sign == _DRAWN), "")
    return first.isalpha()


def _join(marks: list[dict], lines: list[list[dict]]) -> list[dict]:
    """Puts each mark in the line it stands beside, whatever its size; gives back those beside none."""
    spans, apart = [_span(line) for line in lines], []
    for mark in marks:
        beside = [
            (abs(bottom - mark["bottom"]), number)
            for number, (top, bottom) in enumerate(spans)
            if min(bottom, mark["bottom"]) > max(top, mark["top"])
        ]
        if beside:
            lines[min(beside)[1]].append(mark)  # the one whose foot is nearest: what stands on a line shares it at any size
        else:
            apart.append(mark)
    return apart


def _span(line: list[dict]) -> tuple[float, float]:
    return min(word["top"] for word in line), max(word["bottom"] for word in line)
