"""The ruled tables of a PDF in its textual Reading: rebuilt as Markdown, or left as they were."""

import io
import json

import pdfplumber
import pytest

from iris.harness.multimodal import choose, extract, media_ref
from iris.harness.pdf import BadPdf, Pdf
from iris.rag.citations import contains
from iris.rag.ingest import CHUNKING, chunk
from iris.rag.support import CellRef, citation_supports
from iris.schemas.knowledge import Citation
from iris.schemas.media import ExtractMode
from tests.draw_chunking import CORPUS
from tests.draw_fixtures import HEIGHT, MEDIA, WIDTH, Page, pdf, picture

LEFT, TOP, ACROSS, DOWN = 72, 100, 110, 24
AREA = [["Area", "Capo", "Persone"], ["Nord", "Anna", "4"], ["Sud", "Luca", "7"]]
AREA_TEXT = "| Area | Capo | Persone |\n|---|---|---|\n| Nord | Anna | 4 |\n| Sud | Luca | 7 |"


def grid(rows, *, x=LEFT, y=TOP, width=ACROSS, height=DOWN, bold=(), page=None, without=(), ruled=True):
    """A ruled table; `bold`, the numbers of the rows in bold; a cell with a line end has two lines, and its row is as tall;
    `without`, the pieces of border left out, as ("over", row, column) or ("before", row, column)."""
    page = page or Page()
    tops = [y]
    for number, cells in enumerate(rows):
        for column, cell in enumerate(cells):
            for line, words in enumerate(cell.split("\n")):
                if words:
                    page.text(x + column * width + 8, tops[-1] + line * height + 16, words, bold=number in bold)
        tops.append(tops[-1] + height * max(cell.count("\n") + 1 for cell in cells))
    for row in range(len(rows) + 1):
        for column in range(len(rows[0]) + 1):
            at = x + column * width
            if ruled and column < len(rows[0]) and ("over", row, column) not in without:
                page.line(at, tops[row], at + width, tops[row])
            if ruled and row < len(rows) and ("before", row, column) not in without:
                page.line(at, tops[row], at, tops[row + 1])
    return page


def texts(*pages, **options):
    return list(Pdf(pdf(list(pages), **options)).texts(list(range(1, len(pages) + 1))))


def as_before(data, number=1):
    """The text of a page without rebuilding."""
    with pdfplumber.open(io.BytesIO(data)) as document:
        return document.pages[number - 1].filter(lambda thing: "Dingbats" not in thing.get("fontname", "")).extract_text()


def test_the_table_of_the_fixtures():
    [text] = Pdf((MEDIA / "tabella.pdf").read_bytes()).texts([1])
    assert text == "Vendite per area\n\n| Area | Gennaio | Febbraio | Marzo |\n|---|---|---|---|\n| Nord | 120 | 135 | 150 |\n| Sud | 80 | 95 | 110 |"


def test_cells_that_are_not_one_plain_line():
    [text] = texts(grid([["Voce", "Nota"], ["Porta\ndi legno", "A|B"], ["Vetro", ""]]))
    assert text == "| Voce | Nota |\n|---|---|\n| Porta di legno | A\\|B |\n| Vetro |  |"


def test_a_sign_whose_width_is_not_known():
    """The fonts that every reader has declare no width for some signs, as €: it comes 0 points wide."""
    [text] = texts(grid([["Voce", "Prezzo"], ["Porta", "45 €"]]))
    assert text == "| Voce | Prezzo |\n|---|---|\n| Porta | 45 € |"


@pytest.mark.parametrize("after", [0, 0.3, 0.9, 1.5])
def test_a_thin_word_is_of_the_cell_it_stands_in(after):
    page = grid([["Area", "Prezzo"], ["Nord", ""]]).text(182 + after, 140, "€ 120")
    assert texts(page) == ["| Area | Prezzo |\n|---|---|\n| Nord | € 120 |"]


def test_a_thin_word_before_a_border():
    page = grid([["Area", "Prezzo"], ["", "120"]]).text(181.5, 140, "€")
    assert texts(page) == ["| Area | Prezzo |\n|---|---|\n| € | 120 |"]


def test_a_low_word_is_of_the_row_it_stands_in():
    page = grid([["Area", "Capo"], ["", "Anna"]]).text(100, 124.6, "nota", 0.5)  # from 0.2 to 0.7 points under the border
    assert texts(page) == ["| Area | Capo |\n|---|---|\n| nota | Anna |"]


def test_a_hyphen_at_the_end_of_a_line_stays():
    [text] = texts(grid([["Voce", "Ore"], ["Manuten-\nzione", "3"]]))
    assert "| Manuten- zione | 3 |" in text


MONTHS = [["Area", "Gen", "Feb", "Mar"], ["Nord", "120", "135", "150"], ["Sud", "80", "", "110"], ["Est", "", "70", "90"], ["Ovest", "60", "75", ""]]
GAPS = [["Area", "Gen", "Feb"], ["Nord", "120", "135"], ["Sud", "80", ""], ["Est", "", "70"], ["Ovest", "60", "75"]]
ALTERNATE = [["Area", "Gen", "Feb", "Mar"], ["Nord", "120", "135", ""], ["Sud", "", "110", "90"], ["Est", "70", "90", ""], ["Isole", "50", "40", ""]]

IN_BRACKETS = [["Area", "Gen", "Feb"], ["Nord", "(1)", "(2)"], ["Sud", "(2)", "(1)"], ["Est", "(3)", "(5)"], ["Ovest", "", "(4)"], ["Isole", "(4)", ""]]
COUNTING = [["Nr", "Nome", "Ore"], ["1", "Anna", "4"], ["2", "Luca", "5"], ["3", "Ugo", "6"], ["4", "", "7"], ["", "Eva", "7"]]
SHIFTS = [["Nome", "Turno", "Ore"], ["Anna", "(M)", "34"], ["Luca", "(P)", "28"], ["Ugo", "(N)", "51"], ["Eva", "(M)", "41"], ["Pia", "", "39"]]


def undrawn(rows, *columns):
    """The borders before these columns, for `without`."""
    return [("before", row, column) for row in range(len(rows)) for column in columns]


def signs_in_a_cell(*signs):
    """A cell a row with a sign, then a word 30 points after its start."""
    page = grid([["Voce", "Nota"], ["Porta", ""], ["Vetro", ""], ["Muro", ""]])
    for number, sign in enumerate(signs):
        page.text(190, 140 + number * DOWN, sign).text(220, 140 + number * DOWN, "legno")
    return page


def dashes_before_numbers():
    """Two columns with no line between them, their numbers aligned to the right, and a - for no value."""
    rows = [["Area", "Gennaio", "Febbraio"], ["Nord", "", ""], ["Sud", "", ""], ["Est", "", ""], ["Isole", "", ""]]
    page = grid(rows, without=undrawn(rows, 2))
    for number, (first, second) in enumerate([("-", "34"), ("-", "28"), ("-", "51"), ("", "39")]):
        page.text(222, 140 + number * DOWN, first).text(333, 140 + number * DOWN, second)
    return page


def framed(thick):
    """A table whose outer borders are filled rectangles, centred on its edge and full at the corners."""
    outer = [("before", row, column) for row in range(3) for column in (0, 3)] + [("over", row, column) for row in (0, 3) for column in range(3)]
    page, half = grid(AREA, without=outer), thick / 2
    for y in (TOP, TOP + 3 * DOWN):
        page.box(LEFT - half, y - half, 3 * ACROSS + thick, thick)
    for x in (LEFT, LEFT + 3 * ACROSS):
        page.box(x - half, TOP - half, thick, 3 * DOWN + thick)
    return page


LEFT_ALONE = {
    "merged over two columns": lambda: grid([AREA[0], ["Nord e Sud", "", "4"], AREA[2]], without=[("before", 1, 1)]),
    "merged over two rows": lambda: grid(AREA, without=[("over", 2, 1)]),
    "a place without a cell": lambda: grid([*AREA[:2], ["Sud", "Luca", ""]], without=[("before", 2, 3), ("over", 3, 2)]),
    "a last cell that is short": lambda: grid(AREA, without=[("before", 2, 3), ("over", 3, 2)]).line(342, 148, 342, 172).line(292, 172, 342, 172),
    "no lines between the rows": lambda: grid([AREA[0], ["Nord\nSud", "Anna\nLuca", "4\n7"]]),
    "columns with no line between them": lambda: grid(MONTHS, without=undrawn(MONTHS, 2, 3)),
    "columns two by two": lambda: grid(MONTHS, without=undrawn(MONTHS, 1, 3)),
    "columns with no line between them, and a value missing": lambda: grid(GAPS, without=undrawn(GAPS, 2)),
    "columns with no line between them, and another value missing in each row": lambda: grid(ALTERNATE, width=90, without=undrawn(ALTERNATE, 2, 3)),
    "columns with no line between them, of numbers in brackets": lambda: grid(IN_BRACKETS, without=undrawn(IN_BRACKETS, 2)),
    "columns with no line between them, the first of numbers that count up": lambda: grid(COUNTING, without=undrawn(COUNTING, 1)),
    "columns with no line between them, the first of letters in brackets": lambda: grid(SHIFTS, without=undrawn(SHIFTS, 2)),
    "columns with no line between them, the first of dashes": dashes_before_numbers,
    "a list with a wide gap after its numbers": lambda: signs_in_a_cell("1.", "2.", "3."),
    "a list with a wide gap after its marks": lambda: signs_in_a_cell("-", "-", "-"),
    "a thick outer frame": lambda: framed(4.5),
    "a double line under the headings": lambda: grid(AREA).line(72, 128, 402, 128),
    "a double line between two columns": lambda: grid(AREA).line(188, 100, 188, 172),
    "no borders at the sides": lambda: grid(AREA).line(40, 124, 72, 124).text(44, 140, "1."),
    "a word over a border": lambda: grid(AREA).text(170, 140, "Rossi"),
    "a word turned": lambda: grid(AREA).text(170, 146, "Est", turned=90),
    "a word upside down": lambda: grid(AREA).text(170, 134, "Est", turned=180),
    "an image in a cell": lambda: grid(AREA).image(picture(["x"]), 150, 126, 20, 20),
    "an underline": lambda: grid(AREA).line(190, 142, 215, 142),
    "a cell crossed out": lambda: grid(AREA).line(182, 124, 292, 148),
    "a mark in a cell": lambda: grid(AREA).mark(160, 140, "4"),
    "another table over a part of it": lambda: grid([["a", "b"], ["c", "d"]], x=222, y=130, width=130, height=40, page=grid(AREA)),
}


@pytest.mark.parametrize("draw", LEFT_ALONE.values(), ids=LEFT_ALONE)
def test_a_table_left_as_plain_text(draw):
    data = pdf([draw()])
    [text] = Pdf(data).texts([1])
    assert text == as_before(data) != ""
    assert "|" not in text and "---" not in text


def test_a_currency_far_from_its_value_is_no_column():
    assert "| Vetro | € legno |" in texts(signs_in_a_cell("€", "€", "€"))[0]


def test_two_lines_with_a_gap_are_no_columns():
    page = grid([["Voce", "Nota"], ["Porta", ""], ["Vetro", ""]])
    for number in range(2):
        page.text(190, 140 + number * DOWN, "ieri").text(250, 140 + number * DOWN, "oggi")
    assert "| Vetro | ieri oggi |" in texts(page)[0]


def test_tables_one_over_the_other():
    page = grid([["Voce", "Nota"], ["Porta", ""]], width=200, height=90)
    data = pdf([grid([["a", "b"], ["c", "d"]], x=290, y=200, width=40, height=30, page=page)])
    [text] = Pdf(data).texts([1])
    assert text == as_before(data)
    assert "|" not in text


def test_a_table_left_does_not_stop_the_other():
    page = grid([["Voce", "Nota"], ["Porta", "Vetro"]], without=[("before", 1, 1)])
    [text] = texts(grid(AREA, y=300, page=page))
    assert text == f"Voce Nota\nPorta Vetro\n\n{AREA_TEXT}"


def test_a_table_without_words(tmp_path):
    empty = [["", ""], ["", ""]]
    assert texts(grid(empty)) == [""]
    path = tmp_path / "scansione.pdf"
    path.write_bytes(pdf([grid(empty).image(picture(["x"]), 0, 0, WIDTH, HEIGHT)]))
    assert choose(media_ref(path)).rule == "page 1 is an image without text"


def test_text_around_tables():
    page = grid(AREA, page=Page().text(72, 80, "Prima frase."))
    page = grid([["Voce", "Ore"], ["Porta", "3"]], y=300, page=page.text(72, 240, "Seconda frase."))
    assert texts(page) == [f"Prima frase.\n\n{AREA_TEXT}\n\nSeconda frase.\n\n| Voce | Ore |\n|---|---|\n| Porta | 3 |"]


def test_tables_side_by_side():
    page = grid([["Voce", "Ore"], ["Porta", "3"]], x=330, width=80)
    [text] = texts(grid([["Area", "Capo"], ["Nord", "Anna"]], width=80, page=page))
    assert text == "| Area | Capo |\n|---|---|\n| Nord | Anna |\n\n| Voce | Ore |\n|---|---|\n| Porta | 3 |"


def test_words_beside_a_table():
    page = grid(AREA).text(420, 116, "Dati").text(420, 140, "di maggio")
    [text] = texts(page)
    assert text == f"{AREA_TEXT}\n\nDati\ndi maggio"


def test_a_page_without_tables_is_as_before():
    data = (MEDIA / "lineare.pdf").read_bytes()
    assert next(Pdf(data).texts([1])) == as_before(data)


def rounded(page):
    """A card with round corners behind the table, which has its sides on those of the card."""
    page.marks.append(b"0.9 g 72 782 m 82 792 l 392 792 l 402 782 l 402 610 l 392 600 l 82 600 l 72 610 l h f 0 g")
    return page


@pytest.mark.parametrize(
    "behind",
    [
        lambda page: [page.box(72, 100, 330, 24, 0.8), page.box(183, 125, 108, 22, 0.9)],
        lambda page: page.box(60, 90, 360, 100, 0.9),
        lambda page: page.box(0, 0, WIDTH, HEIGHT, 0.95),
        rounded,
    ],
    ids=["shaded cells", "behind the table", "behind the page", "round corners"],
)
def test_a_background_is_no_drawing(behind):
    page = Page()
    behind(page)
    assert texts(grid(AREA, page=page)) == [AREA_TEXT]


def test_borders_of_thin_rectangles():
    page = grid(AREA, ruled=False)
    for row in range(4):
        page.box(72, 100 + row * 24, 330.5, 0.5)
    for column in range(4):
        page.box(72 + column * 110, 100, 0.5, 72.5)
    assert texts(page) == [AREA_TEXT]


def test_an_outer_frame_within_what_is_one_border():
    assert texts(framed(3)) == [AREA_TEXT]


def parted(*parts, gap=5, shift=0, **options):
    """Ruled pieces one under the other, each with borders of its own, as when the upright ones stop at a double line; a cell that is
    None is merged with the one before."""
    page, y = Page(), TOP
    for number, rows in enumerate(parts):
        without = [("before", row, column) for row, cells in enumerate(rows) for column, cell in enumerate(cells) if cell is None]
        grid([[cell or "" for cell in cells] for cells in rows], x=LEFT + number * shift, y=y, page=page, without=without, **options)
        y += len(rows) * DOWN + gap
    return page


TOTAL = ["Totale", "", "11"]
PARTED = {
    "the headings": [AREA[:1], AREA[1:]],
    "a total": [AREA, [TOTAL]],
    "two tables": [AREA, AREA],
    "two single rows over a table": [AREA[:1], AREA[1:2], [*AREA[1:], TOTAL]],
}


@pytest.mark.parametrize("gap", [3.5, 8])
@pytest.mark.parametrize("parts", PARTED.values(), ids=PARTED)
def test_a_double_line_that_the_upright_borders_do_not_cross(parts, gap):
    data = pdf([parted(*parts, gap=gap)])
    assert list(Pdf(data).texts([1])) == [as_before(data)]


def test_a_double_line_with_the_borders_a_little_moved():
    data = pdf([parted(AREA[:1], AREA[1:], shift=2.5)])
    assert list(Pdf(data).texts([1])) == [as_before(data)]


@pytest.mark.parametrize("options", [{"gap": 9}, {"shift": 4}], ids=str)
def test_two_tables_near_each_other(options):
    assert texts(parted(AREA, AREA, **options)) == [f"{AREA_TEXT}\n\n{AREA_TEXT}"]


BAND = [["Sede di Roma", None, None]]
SUMS = [["Totale", None, "11"], ["Media", None, "5"]]  # the names over two columns
PARTED_MERGED = {
    "totals": [AREA, SUMS],
    "one total": [AREA, SUMS[:1]],
    "headings": [[["Area", "2024", None]], AREA[1:]],
    "a band under the headings": [AREA[:1], BAND, AREA[1:]],
    "a band over the totals": [AREA, BAND, SUMS],
    "two bands": [AREA[:1], BAND, BAND, AREA[1:]],
    "totals merged in two ways": [AREA, SUMS, [["Sconto", "2", None], ["Resto", "9", None]]],
}


@pytest.mark.parametrize("gap", [3.5, 8])
@pytest.mark.parametrize("parts", PARTED_MERGED.values(), ids=PARTED_MERGED)
def test_a_double_line_beside_merged_cells(parts, gap):
    data = pdf([parted(*parts, gap=gap)])
    assert list(Pdf(data).texts([1])) == [as_before(data)]


SMALL = [["Totale", "11"], ["Media", "5"]]
UNDER = TOP + 3 * DOWN + 5


def side_by_side(y, small):
    """A table of five columns, and two small ones over or under it, with a column between them."""
    page = grid([[*row, "x", "y"] for row in AREA], y=y, width=90)
    return grid(SMALL, x=LEFT + 3 * 90, y=small, width=90, page=grid(SMALL, y=small, width=90, page=page))


NARROWER = {
    "at the right": lambda: grid(SMALL, x=LEFT + ACROSS, y=UNDER, page=grid(AREA)),
    "two side by side": lambda: side_by_side(TOP, UNDER),
    "two side by side over it": lambda: side_by_side(TOP + 2 * DOWN + 5, TOP),
}


@pytest.mark.parametrize("draw", NARROWER.values(), ids=NARROWER)
def test_a_narrower_piece_near_a_table(draw):
    data = pdf([draw()])
    assert list(Pdf(data).texts([1])) == [as_before(data)]


def test_a_band_that_is_not_between_two_pieces():
    """A title, or a note, of one cell as wide as the table."""
    assert texts(parted(BAND, AREA)) == [f"Sede di Roma\n\n{AREA_TEXT}"]
    assert texts(parted(AREA, BAND)) == [f"{AREA_TEXT}\n\nSede di Roma"]
    assert texts(parted(BAND, AREA, BAND)) == [f"Sede di Roma\n\n{AREA_TEXT}\n\nSede di Roma"]


SUMS_TEXT = "| Totale | 11 |\n|---|---|\n| Media | 5 |"


def test_a_table_with_fewer_columns_that_is_another():
    assert texts(parted(AREA, SUMS, gap=9)) == [f"{AREA_TEXT}\n\n{SUMS_TEXT}"]
    assert texts(grid(SMALL, width=165, y=UNDER, page=grid(AREA))) == [f"{AREA_TEXT}\n\n{SUMS_TEXT}"]


def test_two_tables_with_words_between_them():
    page = parted(AREA, AREA, gap=8).text(80, TOP + 3 * DOWN + 6, "Seconda sede", 6)
    assert texts(page) == [f"{AREA_TEXT}\n\nSeconda sede\n\n{AREA_TEXT}"]


def test_a_word_beside_a_double_line_is_not_between():
    data = pdf([parted(AREA, AREA, gap=8).text(420, TOP + 3 * DOWN + 6, "nota", 6)])
    assert list(Pdf(data).texts([1])) == [as_before(data)]


def test_a_double_line_leaves_the_other_tables():
    page = grid(AREA, y=400, page=parted(AREA[:1], AREA[1:]))
    [text] = texts(page)
    assert text.count("|---|---|---|") == 1 and text.endswith(AREA_TEXT)


THIRD = [["Est", "Rita", "5"], ["Ovest", "Ugo", "6"]]
THIRD_ROWS = "|---|---|---|\n| Est | Rita | 5 |\n| Ovest | Ugo | 6 |"


def test_headings_over_a_page_with_a_double_line():
    """The two pieces are one table that goes on, and hand over what they were given."""
    _, second, third = texts(grid(AREA, bold=[0]), parted(AREA[1:], [TOTAL, ["Media", "", "5"]]), grid(THIRD))
    assert "|" not in second
    assert third == f"| Area | Capo | Persone |\n{THIRD_ROWS}"


TWO_LINES = [["Zona\ngeografica", "Resp.\ndi zona", "Budget"], ["Sud", "Ada", "500"]]
OTHER = [["Zona", "Resp.", "Budget"], ["Sud", "Ada", "500"]]
PERHAPS_ANOTHER = {
    "headings in bold": lambda: grid(OTHER, y=TOP + 2 * DOWN + 5, bold=[0], page=grid(AREA[1:])),
    "headings of two lines": lambda: grid(TWO_LINES, y=TOP + 2 * DOWN + 5, bold=[0], page=grid(AREA[1:])),
    "a single row": lambda: parted(AREA[1:], [TOTAL]),
    "a band": lambda: parted(AREA[1:], BAND, AREA[1:]),
}


@pytest.mark.parametrize("draw", PERHAPS_ANOTHER.values(), ids=PERHAPS_ANOTHER)
def test_no_headings_over_a_page_with_a_part_that_may_be_another_table(draw):
    """Under a double line it may be another table, and the headings its own."""
    _, second, third = texts(grid(AREA, bold=[0]), draw(), grid(THIRD))
    assert "|" not in second
    assert third == f"|  |  |  |\n{THIRD_ROWS}"


@pytest.mark.parametrize("parts", [(AREA[1:], SUMS), (SUMS, AREA[1:])], ids=["under", "over"])
def test_headings_over_a_page_with_merged_cells_near_a_double_line(parts):
    """Merged cells over the rows may be the headings of another table: nothing is handed over."""
    _, second, third = texts(grid(AREA, bold=[0]), parted(*parts), grid(AREA[1:]))
    headings = "| Area | Capo | Persone |" if parts[1] is SUMS else "|  |  |  |"
    assert "|" not in second
    assert third == f"{headings}\n|---|---|---|\n| Nord | Anna | 4 |\n| Sud | Luca | 7 |"


def test_an_empty_row_and_an_empty_column_stay():
    [text] = texts(grid([["Area", "", "Ore"], ["", "", ""], ["Nord", "", "4"]], width=42, height=20))
    assert text == "| Area |  | Ore |\n|---|---|---|\n|  |  |  |\n| Nord |  | 4 |"


@pytest.mark.parametrize("size", [12, 16])
def test_words_that_graze_the_border(size):
    page = grid(AREA, page=Page().text(72, 99.5, "Oggi i gruppi", size))  # its box passes the border by 2 points, or 2.8
    assert texts(page) == [f"Oggi i gruppi\n\n{AREA_TEXT}"]


def test_words_that_graze_the_foot():
    page = grid(AREA).text(72, 179, "Oggi i gruppi")
    assert texts(page) == [f"{AREA_TEXT}\n\nOggi i gruppi"]


def test_words_that_graze_a_side():
    page = grid(AREA).text(404, 140, "nota").text(41.2, 140, "nota.")  # the second passes the side by less than a point
    [text] = texts(page)
    assert text == f"{AREA_TEXT}\n\nnota. nota"


def test_a_superscript_is_no_second_line():
    page = grid([["Stanza", "Pareti"], ["10 m", "24 m"]])
    for x in (106, 216):
        page.text(x, 135, "2", 7)
    assert texts(page) == ["| Stanza | Pareti |\n|---|---|\n| 10 m2 | 24 m2 |"]


@pytest.mark.parametrize("options", [{"corner": (40, -30)}, {"crop": "50 100 560 800"}, {"rotate": 180, "crop": "50 100 560 800"}])
def test_a_page_seen_in_part(options):
    [text] = texts(rounded(grid(AREA)), **options)
    if "rotate" in options:  # upside down, as it is seen
        assert "|" not in text and "Persone" not in text
    else:
        assert text == AREA_TEXT


HEADINGS, *ROWS = AREA
MORE = [["Est", "Marta", "5"], ["Ovest", "Ugo", "2"]]
LAST = [["Isole", "Pia", "3"], ["Estero", "Leo", "1"]]
EMPTY = ["", "", ""]


def written(headings, rows):
    return "\n".join([f"| {' | '.join(headings)} |", "|" + "---|" * len(headings), *(f"| {' | '.join(row)} |" for row in rows)])


def whole_and_alone(*pages):
    """The text of each page, which is the same when the page is asked alone."""
    data = pdf(list(pages))
    found = list(Pdf(data).texts(list(range(1, len(pages) + 1))))
    assert [next(Pdf(data).texts([number])) for number in range(1, len(pages) + 1)] == found
    return found


def test_headings_set_apart_by_their_font():
    first, second = whole_and_alone(grid(AREA, bold=(0,)), grid(MORE))
    assert first == AREA_TEXT
    assert second == "| Area | Capo | Persone |\n|---|---|---|\n| Est | Marta | 5 |\n| Ovest | Ugo | 2 |"


def test_nothing_tells():
    _, second = whole_and_alone(grid(AREA), grid(MORE))
    assert second == "|  |  |  |\n|---|---|---|\n| Est | Marta | 5 |\n| Ovest | Ugo | 2 |"


def test_headings_written_again_in_the_font_of_the_rows():
    _, second, third = whole_and_alone(grid(AREA), grid([HEADINGS, *MORE]), grid(LAST))
    assert second == written(HEADINGS, MORE)
    assert third == written(EMPTY, LAST)


def test_headings_in_bold_but_different():
    other = ["Zona", "Capo", "Addetti"]
    _, second = whole_and_alone(grid(AREA, bold=(0,)), grid([other, *MORE], bold=(0,)))
    assert second == written(other, MORE)


def test_headings_set_apart_only_where_they_go_on():
    """The page before says nothing of its headings; those in bold are told by their own page, and hold for the next."""
    _, second, third = whole_and_alone(grid(AREA), grid([HEADINGS, *MORE], bold=(0,)), grid(LAST))
    assert (second, third) == (written(HEADINGS, MORE), written(HEADINGS, LAST))


def test_bold_names_of_the_rows_are_not_headings():
    page = grid([["", *row[1:]] for row in MORE])
    for number, row in enumerate(MORE):
        page.text(LEFT + 8, TOP + number * DOWN + 16, row[0], bold=number == 0)
    _, second = whole_and_alone(grid(AREA), page)
    assert second == written(EMPTY, MORE)


@pytest.mark.parametrize("bold", [(0,), ()])
def test_one_value_in_bold(bold):
    page = grid([["Est", "", "5"], MORE[1]]).text(LEFT + ACROSS + 8, TOP + 16, "Marta", bold=True)
    _, second, third = whole_and_alone(grid(AREA, bold=bold), page, grid(LAST))
    assert (second, third) == (written(EMPTY, MORE), written(EMPTY, LAST))


def in_bold(rows, *bold):
    """A table with the cells of `bold`, as (row, column), in bold and the others plain."""
    page = grid([["" if (row, column) in bold else cell for column, cell in enumerate(cells)] for row, cells in enumerate(rows)])
    for row, column in bold:
        page.text(LEFT + column * ACROSS + 8, TOP + row * DOWN + 16, rows[row][column], bold=True)
    return page


HOURS = [["Voce", "Ore"], ["Porta", "3"], ["Vetro", "4"]]


@pytest.mark.parametrize(
    ("begins", "goes_on", "bold"),
    [
        (HOURS, [["Est", "5"], ["Ovest", "2"]], [(0, 1)]),
        (AREA, [["Est", "", "5"], ["Ovest", "Ugo", "2"]], [(0, 2)]),
        (HOURS, [["Est", "5"], ["", "2"]], [(0, 0), (0, 1)]),
    ],
    ids=["two columns", "an empty cell", "a name with none under it"],
)
def test_one_value_in_bold_where_no_other_column_tells(begins, goes_on, bold):
    last = [row[: len(begins[0])] for row in LAST]
    _, second, third = whole_and_alone(grid(begins, bold=(0,)), in_bold(goes_on, *bold), grid(last))
    empty = [""] * len(begins[0])
    dashes = "|" + "---|" * len(empty)
    for text, rows in ((second, goes_on), (third, last)):
        assert text.split("\n") == [f"| {' | '.join(row)} |" if row else dashes for row in (empty, None, *rows)]


@pytest.mark.parametrize(("name", "bold"), [("Turno", [(0, 0), (0, 1)]), ("", [(0, 1)])], ids=["all in bold", "an empty first cell"])
def test_headings_of_two_columns(name, bold):
    _, second, third = whole_and_alone(grid(HOURS, bold=(0,)), in_bold([[name, "Minuti"], ["Est", "5"]], *bold), grid([["Isole", "3"], ["Estero", "1"]]))
    assert second == f"| {name} | Minuti |\n|---|---|\n| Est | 5 |"
    assert third == f"| {name} | Minuti |\n|---|---|\n| Isole | 3 |\n| Estero | 1 |"


def test_a_size_that_comes_as_two_sums_is_one():
    """The size of a character is the distance of its top from its foot, which changes in the last decimals with its place."""
    rows, page = [*MORE, LAST[0]], grid([EMPTY] * 3, y=310)
    for number, row in enumerate(rows):
        for column, cell in enumerate(row):
            page.text(LEFT + column * ACROSS + 8, 326 + number * DOWN + 0.3 * number, cell, 9.3)
    _, second = whole_and_alone(grid(AREA), page)
    assert second == written(EMPTY, rows)


def test_two_parts_of_one_font_are_one_font():
    """A font held in part has a mark before its name, another for each part."""
    data = pdf([grid(AREA), grid(MORE, bold=(0,))])
    for name, part in ((b"Helvetica-Bold", b"ABCDEF+Arial"), (b"Helvetica", b"GHIJKL+Arial")):
        told = b"/BaseFont/%s/FirstChar 0/LastChar 255/Widths[%s]/FontDescriptor<</FontName/%s>>/Enc" % (part, b"500 " * 256, part)
        data = data.replace(b"/BaseFont/%s/Enc" % name, told)
    assert list(Pdf(data).texts([1, 2]))[1] == written(EMPTY, MORE)


@pytest.mark.parametrize(("moved", "goes_on"), [(2, True), (-2, True), (5, False)])
def test_columns_at_the_same_places(moved, goes_on):
    _, second = whole_and_alone(grid(AREA, bold=(0,)), grid(MORE, x=LEFT + moved))
    assert second == (written(HEADINGS, MORE) if goes_on else written(MORE[0], MORE[1:]))


def test_another_number_of_columns():
    _, second = whole_and_alone(grid(AREA, bold=(0,)), grid([["Voce", "Ore"], ["Porta", "3"]], width=165))
    assert second == "| Voce | Ore |\n|---|---|\n| Porta | 3 |"


def merged(rows, **options):
    """Rows whose first cell is over two of the three columns of AREA."""
    return grid([[name, "", value] for name, value in rows], without=[("before", row, 1) for row in range(len(rows))], **options)


TOTALS = [["Totale", "11"], ["Media", "5"]]


def test_last_rows_with_merged_cells():
    """The first is a row like the others: its value is no heading."""
    nameless = written(["", ""], TOTALS)
    assert whole_and_alone(grid(AREA, bold=(0,)), merged(TOTALS))[1] == nameless
    assert whole_and_alone(grid(AREA), merged(TOTALS), merged(TOTALS))[1:] == [nameless, nameless]
    assert whole_and_alone(grid(AREA), grid(MORE[:1]), merged(TOTALS))[2] == nameless
    assert whole_and_alone(grid(AREA), merged(TOTALS, bold=(0,)))[1] == written(TOTALS[0], TOTALS[1:])


@pytest.mark.parametrize(("under", "merges"), [(1, True), (2, False)])
def test_lines_under_a_table_before_one_with_fewer_columns(under, merges):
    """Also when the lines are under a row left over from the table, on a page between the two."""
    foot = lambda page: [page.text(72, 700 + number * 18, "Listino") for number in range(under)][0]
    expected = written(["", ""], TOTALS) if merges else written(TOTALS[0], TOTALS[1:])
    assert whole_and_alone(foot(grid(AREA)), merged(TOTALS))[1] == expected
    assert whole_and_alone(grid(AREA), foot(grid(MORE[:1])), merged(TOTALS))[2] == expected


def test_last_rows_merged_in_two_ways():
    """The third page is compared with the table of the first, also when it is asked alone."""
    other = grid([["Sconto", "2", ""], ["Resto", "9", ""]], without=[("before", 0, 2), ("before", 1, 2)])
    for between in (merged(TOTALS), merged(TOTALS[:1])):
        _, _, third = whole_and_alone(grid(AREA), between, other)
        assert third == written(["", ""], [["Sconto", "2"], ["Resto", "9"]])


@pytest.mark.parametrize(("under", "over", "goes_on"), [(1, 1, True), (2, 0, False), (0, 2, False)])
def test_lines_between_the_two(under, over, goes_on):
    before, after = grid(AREA, bold=(0,)), grid(MORE)
    for number in range(under):
        before.text(72, 780 + number * 18, "Listino").text(500, 780 + number * 18, "Pagina 1")
    for number in range(over):
        after.text(72, 40 + number * 18, "Officina Rossi")
    _, second = whole_and_alone(before, after)
    assert second.endswith(written(HEADINGS, MORE) if goes_on else written(MORE[0], MORE[1:]))
    assert second.count("Officina Rossi") == over


def test_a_line_that_grazes_the_table_is_between_the_two():
    _, second = whole_and_alone(grid(AREA, bold=(0,)), grid(MORE).text(72, 99.5, "Oggi i gruppi").text(72, 60, "Listino"))
    assert second == f"Listino\nOggi i gruppi\n\n{written(MORE[0], MORE[1:])}"


def test_an_image_is_no_line():
    _, second = whole_and_alone(grid(AREA, bold=(0,)), grid(MORE).image(picture(["x"]), 72, 10, 60, 60))
    assert second == written(HEADINGS, MORE)


def test_another_table_between_the_two():
    _, second = whole_and_alone(grid([["Voce", "Ore"], ["Porta", "3"]], y=300, page=grid(AREA, bold=(0,))), grid(MORE))
    assert second == written(MORE[0], MORE[1:])


def test_only_the_first_table_of_a_page_goes_on():
    _, second = whole_and_alone(grid(AREA, bold=(0,)), grid([["Zona", "Capo", "Ore"], LAST[0]], y=300, page=grid(MORE)))
    assert second == f"{written(HEADINGS, MORE)}\n\n{written(['Zona', 'Capo', 'Ore'], LAST[:1])}"


def test_over_three_pages():
    pages = [grid(AREA, bold=(0,)), grid(MORE), grid(LAST)]
    assert whole_and_alone(*pages) == [AREA_TEXT, written(HEADINGS, MORE), written(HEADINGS, LAST)]
    assert list(Pdf(pdf(pages)).texts([3, 2])) == [written(HEADINGS, LAST), written(HEADINGS, MORE)]


def test_over_three_pages_when_nothing_tells():
    """The headings of the first page are known to the third, though the second has none."""
    _, second, third = whole_and_alone(grid(AREA), grid(MORE), grid([HEADINGS, *LAST]))
    assert (second, third) == (written(EMPTY, MORE), written(HEADINGS, LAST))


def test_one_row_left_over():
    assert whole_and_alone(grid(AREA, bold=(0,)), grid(MORE[:1]))[1] == written(HEADINGS, MORE[:1])
    assert whole_and_alone(grid(AREA), grid(MORE[:1]))[1] == written(EMPTY, MORE[:1])


def test_one_row_left_over_after_another():
    _, second, third = whole_and_alone(grid(AREA, bold=(0,)), grid(MORE[:1]), grid(LAST[:1]))
    assert (second, third) == (written(HEADINGS, MORE[:1]), written(HEADINGS, LAST[:1]))


def test_one_row_left_over_from_a_table_that_cannot_be_rebuilt():
    _, second, third = whole_and_alone(grid(AREA).line(190, 142, 215, 142), grid(MORE[:1]), grid(LAST[:1]))
    assert (second, third) == (written(EMPTY, MORE[:1]), written(EMPTY, LAST[:1]))


def test_single_rows_over_pages_are_text(tmp_path):
    """A ruled footer, and the ruled header after it: there is no table that goes on."""
    header = ["Rev 3", "Uso interno", "Pag. 2"]
    second = grid([header], y=40).text(72, 100, "Un testo che scorre.").text(72, 116, "Senza tabelle.")
    data = pdf([grid([header], y=780, page=Page().text(72, 100, "Un testo.")), second, grid([header], y=40)])
    (tmp_path / "x.pdf").write_bytes(data)
    before = {number: as_before(data, number) for number in (1, 2, 3)}
    for asked in ([1, 2, 3], [2], [3], [2, 3]):
        read = extract(media_ref(tmp_path / "x.pdf", asked))
        assert read.mode_used is ExtractMode.TEXT
        assert {page.number: page.text for page in read.pages} == {number: before[number] for number in asked}
    assert list(Pdf(data).texts([3, 1, 2])) == [before[3], before[1], before[2]]


def test_single_rows_after_a_page_that_cannot_be_read_are_text():
    data = pdf([grid(AREA, bold=(0,)), grid(MORE[:1]), grid(LAST[:1])])
    data = data.replace(b"/F3<</Type/Font/Subtype/Type1", b"/F3<</Type/Font/Subtype/Type0", 1)
    for asked in ([2, 3], [3, 2], [3]):
        assert list(Pdf(data).texts(asked)) == [{2: "Est Marta 5", 3: "Isole Pia 3"}[number] for number in asked]


def test_a_row_that_does_not_go_on_is_text():
    assert whole_and_alone(grid(AREA, bold=(0,)), grid(MORE[:1], x=LEFT + 20)) == [AREA_TEXT, "Est Marta 5"]


def test_headings_alone_at_the_foot():
    first, second = whole_and_alone(grid([HEADINGS], y=780, bold=(0,)), grid(MORE))
    assert (first, second) == ("Area Capo Persone", written(EMPTY, MORE))


def test_another_table_that_goes_on():
    """One with the same columns and bold headings of its own begins at the top of the second page."""
    other = ["Zona", "Capo", "Addetti"]
    _, _, third = whole_and_alone(grid(AREA, bold=(0,)), grid([other, *MORE], bold=(0,)), grid(LAST))
    assert third == written(other, LAST)


def test_a_piece_that_cannot_be_rebuilt_in_between():
    _, second, third = whole_and_alone(grid(AREA, bold=(0,)), grid(MORE).line(190, 118, 215, 118), grid(LAST))
    assert (second, third) == ("Est Marta 5\nOvest Ugo 2", written(HEADINGS, LAST))


PERHAPS_ANOTHER = {
    "headings in bold": lambda: grid([["Zona", "Capo", "Addetti"], *MORE], bold=(0,)).line(190, 142, 215, 142),
    "headings over two columns": lambda: grid([["Zona", "Persone", ""], *MORE], without=[("before", 0, 2)]),
    "a row alone": lambda: grid(MORE[:1]).line(190, 118, 215, 118),
    "a word over a border in the first row": lambda: grid(MORE).text(170, 116, "Rossi"),
    "rows without lines in the first": lambda: grid([["Zona\nEst", "Capo\nMarta", "Ore\n5"], MORE[1]]),
}


@pytest.mark.parametrize("draw", PERHAPS_ANOTHER.values(), ids=PERHAPS_ANOTHER)
def test_a_piece_that_may_be_of_another_table_hands_no_headings_over(draw):
    _, second, third = whole_and_alone(grid(AREA, bold=(0,)), draw(), grid(LAST))
    assert "|" not in second
    assert third == written(EMPTY, LAST)


BETWEEN = {
    "a total under a double line": lambda: parted(MORE, [TOTAL]),
    "left as text": PERHAPS_ANOTHER["headings in bold"],
    "one value in bold": lambda: in_bold(MORE, (0, 1)),
}


@pytest.mark.parametrize("bold", [(0,), ()], ids=["bold", "plain"])
@pytest.mark.parametrize("draw", BETWEEN.values(), ids=BETWEEN)
def test_headings_written_again_after_a_page_that_hands_none_over(draw, bold):
    """The first row is still compared with, but no longer repeated."""
    _, _, third, fourth = whole_and_alone(grid(AREA, bold=bold), draw(), grid([HEADINGS, *LAST]), grid(MORE))
    assert (third, fourth) == (written(HEADINGS, LAST), written(EMPTY, MORE))


def test_a_table_that_begins_with_a_piece_that_cannot_be_rebuilt():
    _, second = whole_and_alone(grid(AREA, bold=(0,)).line(190, 142, 215, 142), grid(MORE))
    assert second == written(EMPTY, MORE)


WRITTEN_AGAIN = {
    "plain, after a table that cannot be rebuilt": (lambda: grid(AREA).line(190, 142, 215, 142), (), EMPTY, [HEADINGS, *MORE]),
    "bold, after a table that cannot be rebuilt": (lambda: grid(AREA, bold=(0,)).line(190, 142, 215, 142), (0,), HEADINGS, MORE),
    "plain, after the headings alone at the foot": (lambda: grid([HEADINGS], y=780), (), HEADINGS, MORE),
}


@pytest.mark.parametrize(("draw", "bold", "headings", "rows"), WRITTEN_AGAIN.values(), ids=WRITTEN_AGAIN)
def test_headings_written_again_after_a_first_page_left_as_text(draw, bold, headings, rows):
    """A table that cannot be rebuilt where it begins hands over no first row to compare with; the headings alone at the foot are one."""
    first, second = whole_and_alone(draw(), grid([HEADINGS, *MORE], bold=bold))
    assert "|" not in first
    assert second == written(headings, rows)


@pytest.mark.parametrize(("bold", "headings", "rows"), [((), EMPTY, [HEADINGS, *MORE]), ((0,), HEADINGS, MORE)])
def test_a_page_before_that_cannot_be_read(bold, headings, rows):
    """The bold font of the first page is declared of a kind that needs parts it has not."""
    data = pdf([grid(AREA, bold=(0,)), grid([HEADINGS, *MORE], bold=bold), grid(LAST)])
    data = data.replace(b"/F3<</Type/Font/Subtype/Type1", b"/F3<</Type/Font/Subtype/Type0", 1)
    with pytest.raises(BadPdf):
        next(Pdf(data).texts([1]))
    assert list(Pdf(data).texts([2])) == [written(headings, rows)]
    assert list(Pdf(data).texts([3])) == [written(headings, LAST)]


def test_the_cells_of_the_questions_are_whole():
    questions = [json.loads(line) for line in (CORPUS / "domande.jsonl").read_text(encoding="utf-8").splitlines()]
    segments = {
        path.name: [part.content for page in extract(media_ref(path), ExtractMode.TEXT).pages for part in chunk(page.text, CHUNKING)]
        for path in (CORPUS / "documenti").glob("*.pdf")
    }
    without = set()
    for one in questions:
        cell = CellRef(**one["cell"])
        found = segments[cell.source_ref]
        if not any(citation_supports(Citation(one["id"], cell.source_ref, segment), cell) for segment in found):
            without.add(one["id"])
            assert any(
                segment.startswith("|  |  |") and any(contains(cell.row, line) and contains(cell.value, line) for line in segment.split("\n"))
                for segment in found
            )
    assert without == {"n06", "n07"}
