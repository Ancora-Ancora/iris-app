"""The ruled tables of a PDF in its textual Reading: rebuilt as Markdown, or left as they were."""

import io

import pdfplumber
import pytest

from iris.harness.multimodal import choose, media_ref
from iris.harness.pdf import Pdf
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


def as_before(data):
    """The text of the first page without rebuilding."""
    with pdfplumber.open(io.BytesIO(data)) as document:
        return document.pages[0].filter(lambda thing: "Dingbats" not in thing.get("fontname", "")).extract_text()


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


LEFT_ALONE = {
    "merged over two columns": lambda: grid([AREA[0], ["Nord e Sud", "", "4"], AREA[2]], without=[("before", 1, 1)]),
    "merged over two rows": lambda: grid(AREA, without=[("over", 2, 1)]),
    "a place without a cell": lambda: grid([*AREA[:2], ["Sud", "Luca", ""]], without=[("before", 2, 3), ("over", 3, 2)]),
    "a last cell that is short": lambda: grid(AREA, without=[("before", 2, 3), ("over", 3, 2)]).line(342, 148, 342, 172).line(292, 172, 342, 172),
    "no lines between the rows": lambda: grid([AREA[0], ["Nord\nSud", "Anna\nLuca", "4\n7"]]),
    "no borders at the sides": lambda: grid(AREA).line(40, 124, 72, 124).text(44, 140, "1."),
    "a word over a border": lambda: grid(AREA).text(170, 140, "Rossi"),
    "a word turned": lambda: grid(AREA).text(170, 146, "Est", turned=90),
    "a word upside down": lambda: grid(AREA).text(170, 134, "Est", turned=180),
    "an image in a cell": lambda: grid(AREA).image(picture(["x"]), 150, 126, 20, 20),
    "an underline": lambda: grid(AREA).line(190, 142, 215, 142),
    "a cell crossed out": lambda: grid(AREA).line(182, 124, 292, 148),
    "a mark in a cell": lambda: grid(AREA).mark(160, 140, "4"),
}


@pytest.mark.parametrize("draw", LEFT_ALONE.values(), ids=LEFT_ALONE)
def test_a_table_left_as_plain_text(draw):
    data = pdf([draw()])
    [text] = Pdf(data).texts([1])
    assert text == as_before(data) != ""
    assert "|" not in text and "---" not in text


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
