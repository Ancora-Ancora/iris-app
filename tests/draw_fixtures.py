"""Draws the documents of `tests/fixtures/media`, and small ones for single tests.

    python -m tests.draw_fixtures    writes them again

What each holds is in `expected.json`, beside them.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

MEDIA = Path(__file__).parent / "fixtures" / "media"
WIDTH, HEIGHT = 595, 842  # A4, in points

TASKS = ["Chiamare Marta", "Comprare il toner", "Prenotare la sala riunioni"]
COLUMNS = ["Gennaio", "Febbraio", "Marzo"]
ROWS = {"Nord": ["120", "135", "150"], "Sud": ["80", "95", "110"]}
PROSE = [
    "La sede di Torino apre alle otto e chiude alle diciotto.",
    "Il venerdì l'ufficio chiude un'ora prima, alle diciassette.",
    "Chi arriva dopo le dieci avvisa la segreteria con un messaggio.",
    "Le chiavi di riserva sono in portineria, al piano terra.",
]
PROSE_2 = [
    "Il parcheggio ha quaranta posti e si prenota dal portale.",
    "Un posto prenotato e non usato si libera alle nove e trenta.",
]


class Page:
    """The drawing of one page of a PDF, with the origin at the top left."""

    def __init__(self) -> None:
        self.marks: list[bytes] = []
        self.images: list[bytes] = []  # JPEG
        self.typed: list[tuple[str, float, float, str, bool, bool]] = []

    def text(self, x: float, y: float, words: str, size: float = 12, *, bold: bool = False, turned: float = 0) -> Page:
        """`turned` in degrees, counterclockwise, around where the words begin."""
        escaped = words.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)").encode("cp1252")
        place = b"%g %g Td" % (x, HEIGHT - y)
        if turned:
            across, up = (round(part(math.radians(turned)), 6) for part in (math.cos, math.sin))
            place = b"%g %g %g %g %g %g Tm" % (across, up, -up, across, x, HEIGHT - y)
        self.marks.append(b"BT /F%d %g Tf %s (%s) Tj ET" % (3 if bold else 1, size, place, escaped))
        return self

    def mark(self, x: float, y: float, code: str, size: float = 12) -> Page:
        """A character of the symbol font: 4 looks like a tick, 8 like a cross, l like a dot."""
        self.marks.append(b"BT /F2 %g Tf %g %g Td (%s) Tj ET" % (size, x, HEIGHT - y, code.encode("cp1252")))
        return self

    def line(self, x0: float, y0: float, x1: float, y1: float) -> Page:
        self.marks.append(b"%g %g m %g %g l S" % (x0, HEIGHT - y0, x1, HEIGHT - y1))
        return self

    def box(self, x: float, y: float, width: float, height: float, grey: float | None = None) -> Page:
        """A filled rectangle, black without a `grey`, which goes from 0, black, to 1."""
        colour = b"" if grey is None else b"%g g " % grey
        self.marks.append(b"q %s%g %g %g %g re f Q" % (colour, x, HEIGHT - y - height, width, height))
        return self

    def image(self, picture: Image.Image, x: float, y: float, width: float, height: float) -> Page:
        self.images.append(jpeg(picture))
        name = len(self.images)
        self.marks.append(b"q %g 0 0 %g %g %g cm /I%d Do Q" % (width, height, x, HEIGHT - y - height, name))
        return self

    def type(self, x: float, y: float, words: str, kind: str = "Widget", *, drawn: bool = True, hidden: bool = False) -> Page:
        """Words added over the page by who uses it: in a field to fill, `Widget`, a text box, `FreeText`, or a `Stamp`;
        in a box to tick, `Btn`, the character of the symbol font that ticks it;
        with `drawn` false the file says them but not how they look, as some programs leave them."""
        self.typed.append((kind, x, y, words, drawn, hidden))
        return self


def pdf(pages: list[Page], *, locked: bool = False, corner: tuple[int, int] = (0, 0), crop: str = "", rotate: int = 0, inherited: bool = False, symbols: str = "/BaseFont/ZapfDingbats", font: bytes = b"") -> bytes:
    """The pages as a PDF; `locked` declares a password, which no one knows; `corner` is where a page starts;
    `crop`, four numbers, the part of each page that is seen, before it is turned by `rotate`; `inherited`, the pages have their box from their parent;
    `symbols`, what the file says of its symbol font; `font`, the start of a font to embed, which is then object 4."""
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"", b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>"]
    if font:
        objects.append(b"<</Length %d/Length1 %d>>stream\n%s\nendstream" % (len(font), len(font), font))
    kids, fields = [], []
    marking = b"/F2<</Type/Font/Subtype/Type1%s>>" % symbols.encode()
    bold = b"/F3<</Type/Font/Subtype/Type1/BaseFont/Helvetica-Bold/Encoding/WinAnsiEncoding>>"
    box = b"/MediaBox[%d %d %d %d]" % (*corner, corner[0] + WIDTH, corner[1] + HEIGHT)
    for page in pages:
        named, added = [], b""
        for number, data in enumerate(page.images, start=1):
            with Image.open(io.BytesIO(data)) as picture:
                size = picture.size
            head = b"<</Type/XObject/Subtype/Image/Width %d/Height %d/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length %d>>" % (*size, len(data))
            objects.append(head + b"stream\n" + data + b"\nendstream")
            named.append(b"/I%d %d 0 R" % (number, len(objects)))
        for kind, x, y, words, drawn, hidden in page.typed:
            left, low, said = corner[0] + x, corner[1] + HEIGHT - y - 5, words.encode("cp1252")
            tick, field = kind == "Btn", kind in ("Widget", "Btn")
            marks = b"/Tx BMC BT /F%d 12 Tf 2 5 Td (%s) Tj ET EMC" % (2 if tick else 1, said)
            look = b"<</Type/XObject/Subtype/Form/BBox[0 0 200 18]/Resources<</Font<</F1 3 0 R%s>>>>/Length %d>>stream\n%s\nendstream"
            objects.append(look % (marking if tick else b"", len(marks), marks))
            objects.append(
                b"<</Type/Annot/Subtype/%s/Rect[%g %g %g %g]/F %d/DA(/F1 12 Tf 0 g)" % (b"Widget" if field else kind.encode(), left, low, left + 200, low + 18, 2 if hidden else 4)
                + (b"/FT/Btn/T(f%d)/V/Yes/AS/Yes" % len(objects) if tick else b"/FT/Tx/T(f%d)/V(%s)" % (len(objects), said) if field else b"/Contents(%s)" % said)
                + ((b"/AP<</N<</Yes %d 0 R>>>>>>" if tick else b"/AP<</N %d 0 R>>>>") % len(objects) if drawn else b">>")
            )
            added += b"%d 0 R " % len(objects)
            if field:
                fields.append(b"%d 0 R" % len(objects))
        marks = b"\n".join(([b"1 0 0 1 %d %d cm" % corner] if any(corner) else []) + page.marks)
        objects.append(b"<</Length %d>>stream\n%s\nendstream" % (len(marks), marks))
        objects.append(
            b"<</Type/Page/Parent 2 0 R%s%s/Contents %d 0 R/Resources<</Font<</F1 3 0 R%s>>/XObject<<%s>>>>"
            % (b"" if inherited else box, b"/CropBox[%s]" % crop.encode() if crop else b"", len(objects), (marking if b"/F2 " in marks else b"") + (bold if b"/F3 " in marks else b""), b"".join(named))
            + (b"/Annots[%s]" % added if added else b"")
            + (b"/Rotate %d>>" % rotate if rotate else b">>")
        )
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<</Type/Pages/Kids[%s]/Count %d%s>>" % (b" ".join(kids), len(kids), box if inherited else b"")
    if fields:
        objects[0] = b"<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[%s]/DR<</Font<</F1 3 0 R>>>>/DA(/F1 12 Tf 0 g)>>>>" % b" ".join(fields)
    more = b""
    if locked:
        objects.append(b"<</Filter/Standard/V 1/R 2/P -4/O<%s>/U<%s>>>" % (b"41" * 32, b"42" * 32))
        more = b"/Encrypt %d 0 R/ID[<00><00>]" % len(objects)
    out, starts = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        starts.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % at for at in starts)
    out += b"trailer<</Size %d/Root 1 0 R%s>>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, more, table)
    return bytes(out)


def written(picture: Image.Image, kind: str, **options: object) -> bytes:
    out = io.BytesIO()
    picture.save(out, kind, **options)
    return out.getvalue()


def png(picture: Image.Image) -> bytes:
    return written(picture, "PNG")


def jpeg(picture: Image.Image) -> bytes:
    return written(picture, "JPEG", quality=85)


def picture(lines: list[str], width: int = 900, height: int = 500, size: int = 44) -> Image.Image:
    """Words on white, one line under the other."""
    drawn = Image.new("RGB", (width, height), "white")
    pen, font = ImageDraw.Draw(drawn), ImageFont.load_default(size)
    for number, words in enumerate(lines):
        pen.text((40, 40 + number * size * 2), words, "black", font)
    return drawn


def notes() -> Image.Image:
    return picture(["Da fare", *(f"- {task}" for task in TASKS)])


def table_picture() -> Image.Image:
    drawn = Image.new("RGB", (900, 320), "white")
    pen, font = ImageDraw.Draw(drawn), ImageFont.load_default(36)
    for row, cells in enumerate([["", *COLUMNS], *([name, *values] for name, values in ROWS.items())]):
        for column, words in enumerate(cells):
            corner = (20 + column * 215, 20 + row * 90)
            pen.rectangle((*corner, corner[0] + 215, corner[1] + 90), outline="black", width=3)
            pen.text((corner[0] + 20, corner[1] + 22), words, "black", font)
    return drawn


def prose(lines: list[str]) -> Page:
    page = Page()
    for number, words in enumerate(lines):
        page.text(72, 90 + number * 18, words)
    return page


def table_page(*, ruled: bool) -> Page:
    page = Page().text(72, 80, "Vendite per area", 16)
    rows = [["Area", *COLUMNS], *([name, *values] for name, values in ROWS.items())]
    for row, cells in enumerate(rows):
        for column, words in enumerate(cells):
            page.text(80 + column * 110, 130 + row * 24, words)
    if ruled:
        for row in range(len(rows) + 1):
            page.line(72, 114 + row * 24, 512, 114 + row * 24)
        for column in range(5):
            page.line(72 + column * 110, 114, 72 + column * 110, 114 + 24 * len(rows))
    return page


def scanned(lines: list[str]) -> Page:
    return Page().image(picture(lines, 827, 1170, 40), 0, 0, WIDTH, HEIGHT)


def all_files() -> dict[str, bytes]:
    figure = prose(PROSE[:2]).image(picture(["Pianta del primo piano"], 900, 700), 72, 200, 450, 350)
    return {
        "appunti.png": png(notes()),
        "tabella.png": png(table_picture()),
        "tabella.pdf": pdf([table_page(ruled=True)]),
        "senza-bordi.pdf": pdf([table_page(ruled=False)]),
        "lineare.pdf": pdf([prose(PROSE), prose(PROSE_2)]),
        "figura.pdf": pdf([figure]),
        "scansione.pdf": pdf([scanned(["Verbale", "Presenti: 12"]), scanned(["Distanza: 115 km"]), scanned(["Firmato: Anna Verdi"])]),
    }  # fmt: skip


def main() -> None:
    for name, data in all_files().items():
        (MEDIA / name).write_bytes(data)
    expected = {"tasks": TASKS, "columns": COLUMNS, "rows": ROWS, "lineare.pdf": [PROSE, PROSE_2]}
    (MEDIA / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
