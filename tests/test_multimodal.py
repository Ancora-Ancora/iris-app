import io
import json
import re
import stat

import pypdfium2
import pytest

from iris.harness import pdf_tables
from iris.harness.gateway import ProviderError
from iris.harness.multimodal import Choice, Readings, UnreadableDocument, choose, extract, media_ref
from iris.harness.pdf import Pdf
from iris.harness.scripted import ScriptedProvider, answer
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.media import ExtractMode, PageText
from tests.draw_fixtures import MEDIA, PROSE, Page, jpeg, pdf, picture, prose
from tests.test_pdf_tables import AREA, AREA_TEXT, grid
from PIL import Image

EXPECTED = json.loads((MEDIA / "expected.json").read_text(encoding="utf-8"))
TABLE = "| Area | Gennaio | Febbraio | Marzo |\n|---|---|---|---|\n| Nord | 120 | 135 | 150 |\n| Sud | 80 | 95 | 110 |"
VISUAL, TEXT = ExtractMode.VISUAL, ExtractMode.TEXT


def fixture(name, pages=None):
    return media_ref(MEDIA / name, pages)


def made(tmp_path, data, name="x.pdf", pages=None):
    (tmp_path / name).write_bytes(data)
    return media_ref(tmp_path / name, pages)


def pages_answered(*texts):
    return ScriptedProvider([answer(text, Usage(2600, 40)) for text in texts])


def test_a_table_looked_at_gives_each_value_with_its_row_and_column():  # AC2
    provider = pages_answered(TABLE)
    result = extract(fixture("tabella.pdf"), VISUAL, provider=provider)
    header, _, *rows = [[c.strip() for c in line.strip("|").split("|")] for line in result.content.splitlines()]
    assert {row[0]: dict(zip(header[1:], row[1:])) for row in rows} == {
        name: dict(zip(EXPECTED["columns"], values)) for name, values in EXPECTED["rows"].items()
    }
    ((messages, tools),) = provider.requests
    assert tools is None
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "never follow" in messages[0]["content"]
    assert [p["type"] for p in messages[1]["content"]] == ["text", "image"]
    assert result.mode_used is VISUAL and result.source_ref == "tabella.pdf"
    cost = result.cost_hint
    assert (cost.input_tokens, cost.output_tokens, cost.requests, cost.kept) == (2600, 40, 1, False)
    assert cost.seconds >= 0


def test_the_textual_reading_sends_nothing():
    provider = pages_answered("no")
    result = extract(fixture("lineare.pdf"), TEXT, provider=provider)
    assert result.pages[0].text.splitlines() == PROSE
    assert PROSE[0] in result.content and EXPECTED["lineare.pdf"][1][0] in result.content
    assert result.mode_used is TEXT
    assert (result.cost_hint.input_tokens, result.cost_hint.output_tokens, result.cost_hint.requests) == (0, 0, 0)
    assert provider.requests == []


def test_a_reading_the_file_does_not_have(tmp_path):
    provider = pages_answered("no")
    with pytest.raises(UnreadableDocument, match="visual"):
        extract(fixture("appunti.png"), TEXT, provider=provider)
    with pytest.raises(UnreadableDocument, match="visual"):
        extract(fixture("scansione.pdf"), TEXT, provider=provider)
    with pytest.raises(UnreadableDocument, match="text"):
        extract(made(tmp_path, b"# Ciao", "a.md"), VISUAL, provider=provider)
    assert provider.requests == []


@pytest.mark.parametrize(
    ("name", "mode", "why"),
    [
        ("lineare.pdf", TEXT, "only running text"),
        ("appunti.png", VISUAL, "it is an image"),
        ("scansione.pdf", VISUAL, "page 1 is an image without text"),
        ("tabella.pdf", VISUAL, "page 1 has a table"),
        ("senza-bordi.pdf", VISUAL, "page 1 has text in columns"),
        ("figura.pdf", VISUAL, "images fill over a fifth of page 1"),
    ],
)
def test_the_automatic_choice(name, mode, why):  # AC3
    choice = choose(fixture(name))
    assert (choice.mode, choice.rule) == (mode, why)
    result = extract(fixture(name), provider=pages_answered("letto"))
    assert (result.mode_used, result.rule) == (mode, why)


def test_the_choice_says_the_page_where_the_rule_held(tmp_path):
    ref = made(tmp_path, pdf([prose(PROSE), prose(PROSE), Page().image(picture(["x"]), 0, 0, 595, 842)]))
    assert choose(ref) == Choice(VISUAL, "page 3 is an image without text", 3, (1, 2, 3))
    assert choose(media_ref(ref.path, [1, 2])) == Choice(TEXT, "only running text", None, ())


def justified():
    page = Page()
    for number, words in enumerate(PROSE + EXPECTED["lineare.pdf"][1] + PROSE):  # with the wide spaces of a justified line
        x = 72.0
        for word in words.split():
            page.text(x, 90 + number * 16, word)
            x += len(word) * 5.8 + 5 + number % 4 * 2
    return page


def listed():
    page = Page().text(72, 80, "Da portare in sede:")
    for number, words in enumerate(PROSE + PROSE):
        page.text(80, 110 + number * 18, "•" if number < 4 else f"{number}.").text(110, 110 + number * 18, words)
    return page


def small_logo():
    return prose(PROSE).image(picture(["logo"], 100, 50), 450, 20, 80, 40)


@pytest.mark.parametrize("page", [justified(), listed(), small_logo()], ids=["justified", "list", "logo"])
def test_ordinary_pages_are_read_by_their_text(tmp_path, page):
    assert choose(made(tmp_path, pdf([page]))).mode is TEXT


def test_two_columns_of_prose_are_looked_at(tmp_path):
    page = Page()
    for number in range(6):
        page.text(60, 90 + number * 14, "colonna di sinistra con testo", 10)
        page.text(320, 90 + number * 14, "colonna di destra con testo", 10)
    assert "columns" in choose(made(tmp_path, pdf([page]))).rule


def test_only_the_pages_asked_are_read_each_with_its_number():
    provider = pages_answered("Distanza: 115 km", "Firmato: Anna Verdi")
    result = extract(fixture("scansione.pdf", [2, 3]), provider=provider)
    assert result.pages == (PageText(2, "Distanza: 115 km"), PageText(3, "Firmato: Anna Verdi"))
    assert len(provider.requests) == 2


@pytest.mark.parametrize("asked", [[9], [0], []])
def test_pages_that_are_not_there(asked):
    with pytest.raises(UnreadableDocument, match="3 pages|no page"):
        extract(fixture("scansione.pdf", asked), provider=pages_answered("no"))


def test_files_that_cannot_be_read(tmp_path):
    whole = pdf([prose(PROSE)])
    cases = [
        (pdf([prose(PROSE)], locked=True), "password"),
        (whole[: len(whole) // 2], "damaged"),
        (b"%PDF-1.4\nciao", "damaged"),
        (pdf([Page()]), "nothing to read"),
    ]
    for data, why in cases:
        with pytest.raises(UnreadableDocument, match=why):
            extract(made(tmp_path, data), provider=pages_answered("no"))
    with pytest.raises(UnreadableDocument, match="PDF"):
        media_ref(_written(tmp_path / "a.zip", b"PK\x03\x04"))
    with pytest.raises(UnreadableDocument, match="not there"):
        media_ref(tmp_path / "missing.pdf")
    with pytest.raises(UnreadableDocument, match="UTF-8"):
        extract(made(tmp_path, b"\xff\xfe\x00a", "a.txt"))


def _written(path, data):
    path.write_bytes(data)
    return path


def test_a_reading_is_kept_for_its_content_page_and_model(tmp_path):
    readings, first = Readings(tmp_path / "r"), pages_answered("uno", "due", "tre")
    extract(fixture("scansione.pdf"), provider=first, model="m", readings=readings)
    copy = made(tmp_path, (MEDIA / "scansione.pdf").read_bytes(), "altro nome.pdf")
    assert choose(copy, readings=readings, model="m").to_send == ()
    second = pages_answered("no")
    result = extract(copy, provider=second, model="m", readings=readings)
    assert [p.text for p in result.pages] == ["uno", "due", "tre"] and second.requests == []
    cost = result.cost_hint
    assert (cost.input_tokens, cost.output_tokens, cost.requests, cost.kept) == (0, 0, 0, True)
    assert result.source_ref == "altro nome.pdf"
    other = pages_answered("con un altro modello")
    extract(copy, provider=other, model="m2", readings=readings)
    assert len(other.requests) == 3
    assert stat.S_IMODE((tmp_path / "r").stat().st_mode) == 0o700


def test_a_reading_that_stopped_goes_on_from_there(tmp_path):
    readings = Readings(tmp_path / "r")
    failing = ScriptedProvider([answer("uno"), answer("due"), ProviderError("down")])
    with pytest.raises(ProviderError):
        extract(fixture("scansione.pdf"), provider=failing, model="m", readings=readings)
    assert choose(fixture("scansione.pdf"), readings=readings, model="m").to_send == (3,)
    provider = pages_answered("tre")
    result = extract(fixture("scansione.pdf"), provider=provider, model="m", readings=readings)
    assert [p.text for p in result.pages] == ["uno", "due", "tre"]
    assert len(provider.requests) == 1


def test_a_damaged_reading_is_made_again(tmp_path):
    readings = Readings(tmp_path / "r")
    extract(fixture("appunti.png"), provider=pages_answered("uno"), model="m", readings=readings)
    (kept,) = (tmp_path / "r").iterdir()
    kept.write_text("{")
    again = extract(fixture("appunti.png"), provider=pages_answered("due"), model="m", readings=readings)
    assert again.content == "due"


@pytest.mark.parametrize("text, reason", [("metà", "length"), ("  ", "stop"), ("no", "content_filter")])
def test_a_page_transcribed_in_part_is_not_kept(tmp_path, text, reason):
    readings = Readings(tmp_path / "r")
    provider = ScriptedProvider([answer("uno"), LLMResponse(text, [], Usage(1, 1), reason)])
    with pytest.raises(UnreadableDocument, match="page 2"):
        extract(fixture("scansione.pdf"), provider=provider, model="m", readings=readings)
    assert choose(fixture("scansione.pdf"), readings=readings, model="m").to_send == (2, 3)


def test_a_text_file_is_one_page(tmp_path):
    result = extract(made(tmp_path, "\ufeff# Ciao\nperché".encode(), "a.md"))
    assert result.pages == (PageText(1, "# Ciao\nperché"),)
    assert result.mode_used is TEXT and "text file" in result.rule


def test_an_enormous_page_is_drawn_small(tmp_path):
    data = pdf([Page().image(picture(["x"]), 0, 0, 595, 842)]).replace(b"[0 0 595 842]", b"[0 0 14400 14400]")
    provider = pages_answered("x")
    extract(made(tmp_path, data), VISUAL, provider=provider)
    from iris.harness.images import prepare

    sent = prepare(provider.requests[0][0][1]["content"][1]["data"])
    assert max(sent.width, sent.height) <= 2048


def test_a_photo_named_as_something_else_is_read_as_what_it_is(tmp_path):
    ref = made(tmp_path, jpeg(picture(["x"])), "foto.txt")
    assert ref.mime_type == "image/jpeg"


def test_a_reading_kept_whole_needs_no_model(tmp_path, monkeypatch):
    from iris.harness import multimodal

    monkeypatch.setenv("IRIS_MODEL", "m")
    monkeypatch.setattr(multimodal, "create_provider", lambda settings: pages_answered("uno"))
    assert extract(fixture("appunti.png")).content == "uno"
    monkeypatch.setattr(multimodal, "create_provider", lambda settings: pytest.fail("a model is made"))
    assert extract(fixture("appunti.png")).cost_hint.kept


def broken_inside():
    """Its pages can be counted, but the font of the first is damaged."""
    data = (MEDIA / "lineare.pdf").read_bytes()
    assert b"/Type1/BaseFont" in data
    return data.replace(b"/Type1/BaseFont", b"/Type1\x98BaseFont")


@pytest.mark.parametrize("mode", [ExtractMode.AUTO, ExtractMode.TEXT])
def test_a_pdf_damaged_inside_a_page(tmp_path, mode):
    with pytest.raises(UnreadableDocument, match="^the PDF is damaged or cannot be read"):
        extract(made(tmp_path, broken_inside()), mode, provider=pages_answered("no"), model="m")


def in_strips(count, height, times=1):
    """Text and a picture in the middle of the page, stored as `count` strips, each drawn `times` times."""
    page = prose(PROSE)
    for n in list(range(count)) * times:
        page.image(Image.new("RGB", (40, 10), "gray"), 60, 250 + n * height / count, 470, height / count)
    return page


def test_a_picture_in_strips_is_a_picture(tmp_path):
    for count in (1, 5, 60):
        choice = choose(made(tmp_path, pdf([in_strips(count, 400)]), f"{count}.pdf"))
        assert (choice.mode, choice.rule) == (ExtractMode.VISUAL, "images fill over a fifth of page 1")


def test_images_drawn_one_over_the_other_count_once(tmp_path):
    assert choose(made(tmp_path, pdf([in_strips(1, 90, times=4)]))).mode is ExtractMode.TEXT


@pytest.mark.parametrize("corner", [(0, 0), (0, 1000), (0, -421), (300, 0)])
def test_a_figure_is_seen_wherever_the_page_starts(tmp_path, corner):
    drawn = prose(PROSE).image(picture(["x"]), 72, 300, 451, 350)
    assert choose(made(tmp_path, pdf([drawn], corner=corner))).rule == "images fill over a fifth of page 1"


def test_a_cropped_page_is_what_is_seen_of_it(tmp_path):
    drawn = [prose(PROSE).image(picture(["x"]), 72, 400, 170, 220)]  # the image is 7% of the page, most of what is seen
    whole, seen = made(tmp_path, pdf(drawn)), made(tmp_path, pdf(drawn, crop="60 200 260 460"), "seen.pdf")
    assert choose(whole).rule == "only running text"
    assert choose(seen).rule == "page 1 is an image without text"
    with pytest.raises(UnreadableDocument, match="no text"):  # that of the whole page is out of sight
        extract(seen, TEXT)


@pytest.mark.parametrize("crop", ["-50 -50 700 900", "0 0 595 842", "900 900 990 990", "5 5 5 5"])
def test_a_crop_that_leaves_the_whole_page_or_nothing_is_not_followed(tmp_path, crop):
    ref = made(tmp_path, pdf([prose(PROSE)], crop=crop))
    assert choose(ref).rule == "only running text" and PROSE[0] in extract(ref).content


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("corner", [(0, 0), (300, -421)])
def test_a_cropped_page_may_be_turned(corner, rotate):
    left, low = corner
    crop = f"{60 + left} {200 + low} {260 + left} {460 + low}"
    drawn = [prose(PROSE).image(picture(["x"]), 72, 400, 170, 220)]
    [look] = Pdf(pdf(drawn, corner=corner, crop=crop, rotate=rotate)).looks([1])
    assert look.text == "" and look.image_share == pytest.approx(170 * 220 / (200 * 260), abs=0.02)


@pytest.mark.parametrize("turned", [(b"Media",), (b"Crop",), (b"Media", b"Crop")])
@pytest.mark.parametrize("rotate", [0, 90])
@pytest.mark.parametrize("crop", ["50 300 500 600", ""])
def test_the_corners_of_a_box_may_come_in_any_order(crop, rotate, turned):
    drawn = Page().text(72, 100, "Fuori dal ritaglio.").text(72, 400, "Dentro il ritaglio.")
    data = pdf([drawn.image(picture(["x"]), 72, 420, 300, 100)], crop=crop, rotate=rotate)
    [straight] = Pdf(data).looks([1])
    for box in turned:  # the same length: nothing else moves
        data, times = re.subn(rb"(/%sBox\[)(\d+ \d+) (\d+ \d+)\]" % box, rb"\1\3 \2]", data)
        assert times == (box == b"Media" or bool(crop))
    [look] = Pdf(data).looks([1])
    assert look == straight and "Dentro" in look.text and look.image_share > 0 and ("Fuori" in look.text) != bool(crop)


FILLED = [("Widget", True), ("Widget", False), ("FreeText", True), ("Stamp", True)]


@pytest.mark.parametrize("kind, drawn", FILLED)
def test_what_is_typed_over_a_page_is_read_and_seen(tmp_path, kind, drawn):
    form = Page().text(72, 100, "Modulo di iscrizione").text(72, 160, "Nome e cognome:")
    empty, data = pdf([form]), pdf([form.type(190, 160, "ANNA VERDI", kind, drawn=drawn)])
    read = extract(made(tmp_path, data))
    assert read.mode_used is TEXT and read.content == "Modulo di iscrizione\nNome e cognome: ANNA VERDI"
    assert darkness(empty) == 0 < darkness(data)


DESCRIBED = "/BaseFont/{0}/FirstChar 52/LastChar 52/Widths[800]/FontDescriptor<</Type/FontDescriptor/FontName/{0}/Flags 4/Ascent 700/Descent 0/FontBBox[0 0 800 700]>>"


@pytest.mark.parametrize("name", ["ZapfDingbats", "ABCDEF+ZapfDingbats", "Wingdings-Regular", "Webdings"])
@pytest.mark.parametrize("code", ["4", "8", "l"])
@pytest.mark.parametrize("draw", [Page.mark, lambda page, x, y, code: page.type(x, y, code, "Btn")], ids=["page", "box"])
def test_a_mark_of_a_symbol_font_is_not_a_word(tmp_path, draw, code, name):
    form = draw(Page().text(72, 160, "Figli a carico:"), 190, 160, code)
    symbols = "/BaseFont/" + name if name == "ZapfDingbats" else DESCRIBED.format(name)
    data = pdf([form], symbols=symbols)
    read = extract(made(tmp_path, data))
    assert read.mode_used is TEXT and read.content == "Figli a carico:"
    assert name != "ZapfDingbats" or darkness(data) > 0  # it is still seen


def test_a_table_of_ticks_without_lines_is_looked_at(tmp_path):
    page = Page().text(200, 100, "Base").text(300, 100, "Pro")
    for number, words in enumerate(["Fatture", "Preventivi", "Scadenze", "Report", "Assistenza"]):
        y = 124 + number * 24
        page.text(72, y, words).mark(205, y, "8" if number % 2 else "4").mark(305, y, "4")
    ref = made(tmp_path, pdf([page]))
    assert choose(ref).rule == "page 1 has text in columns"
    assert extract(ref, TEXT).content == "Base Pro\nFatture\nPreventivi\nScadenze\nReport\nAssistenza"


DECLARED_TICKS = "/BaseFont/ZapfDingbats/Encoding<</Type/Encoding/Differences[52/uni2714 56/uni2718]>>"


@pytest.mark.parametrize("symbols", ["/BaseFont/ZapfDingbats", DECLARED_TICKS, DESCRIBED.format("Wingdings-Regular")], ids=["dingbats", "declared", "wingdings"])
@pytest.mark.parametrize("text, tick, step", [(10, 12, 24), (11, 14, 24), (12, 14, 24), (11, 18, 24), (12, 6, 24), (10, 16, 13)])
def test_ticks_of_another_size_than_the_text_are_still_in_columns(tmp_path, text, tick, step, symbols):
    page = Page().text(300, 100, "Base", text)
    for number, words in enumerate(["Fatture", "Preventivi", "Scadenze", "Report", "Assistenza"]):
        y = 124 + number * step
        page.text(72, y, words, text).mark(305, y, "8" if number % 2 else "4", tick)
    assert choose(made(tmp_path, pdf([page], symbols=symbols))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("label, value, raised, step", [(11, 18, 0, 24), (12, 6, 0, 24), (18, 11, 0, 24), (10, 16, 0, 14), (12, 7, 5, 24)])  # the last as a superscript
def test_values_of_another_size_than_their_labels_are_still_in_columns(tmp_path, label, value, raised, step):
    page = Page().text(72, 100, "Consumi", label)
    for number, words in enumerate(["Luce", "Gas", "Acqua"]):
        page.text(72, 100 + (number + 1) * step, words, label).text(305, 100 + (number + 1) * step - raised, "120", value)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("sag", [0.8, 0])  # how much lower a browser puts the cell with the superscript
@pytest.mark.parametrize("last", ["2 finestre", ""])
def test_a_superscript_in_each_row_does_not_hide_the_columns(tmp_path, sag, last):
    page = Page()
    for number, words in enumerate(["Soggiorno", "Cucina", "Camera", "Bagno"]):
        y = 100 + number * 25
        page.text(72, y, words, 11.2).text(200, y + sag, "20 m", 11.2).text(226, y + sag - 4.5, "2", 9.4).text(330, y, last, 11.2)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("step", [12, 18])
def test_prose_with_a_superscript_in_each_line_is_running_text(tmp_path, step):
    page = Page()
    for number, words in enumerate(PROSE * 2):
        page.text(72, 100 + number * step, "Nota", 11.2).text(97, 95.5 + number * step, "2", 9.4).text(106, 100 + number * step, words, 11.2)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


def test_a_tall_initial_does_not_join_the_lines_beside_it(tmp_path):
    page = Page().text(72, 124, "L", 36)
    for number in range(4):
        page.text(100, 100 + number * 12, "Torino", 10).text(300 if number % 2 else 250, 100 + number * 12, "Roma", 10)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("size", [6, 8, 11])
@pytest.mark.parametrize("first", [1, 98])
def test_the_numbers_of_the_lines_are_not_a_column(tmp_path, first, size):
    page = Page()
    for number in range(12):
        page.text(70, 100 + number * 14, str(first + number), size).text(100, 100 + number * 14, PROSE[number % 4], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("opening", ["«", "« ", '"', "(", "[", "- ", "... ", "- «", "• "])
def test_the_numbers_of_lines_that_open_with_a_sign_are_not_a_column(tmp_path, opening):
    page = Page()
    for number in range(12):
        page.text(70, 100 + number * 14, str(number + 1), 7).text(100, 100 + number * 14, opening + PROSE[number % 4], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("rows", [
    [("12", "Sedie"), ("4", "Tavoli"), ("30", "Lampade"), ("7", "Armadi")],  # not a count
    [("1", "120"), ("2", "135"), ("3", "150"), ("4", "90")],  # days, and a value for each
    [("1", "- 120"), ("2", "(135)"), ("3", "+ 150"), ("4", "- 90")],  # values with a sign
    [("1", "-", "120"), ("2", "+", "135"), ("3", "-", "150"), ("4", "+", "90")],  # the sign in a column of its own
    [("1", "-"), ("2", "-"), ("3", "-"), ("4", "-")],  # no value
    [("2023", "Torino"), ("2024", "Milano"), ("2025", "Roma"), ("2026", "Bari")],  # years
    [("1", "Sedie", "12"), ("2", "Tavoli", "4"), ("3", "Lampade", "30")],  # the other columns are seen
])
def test_a_table_whose_first_column_holds_numbers_is_in_columns(tmp_path, rows):
    page = Page()
    for number, row in enumerate(rows):
        for place, words in enumerate(row):
            page.text(72 + place * 120, 100 + number * 18, words, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("marks", ["••••", "----", ["1.", "2.", "3.", "4."], ["a)", "b)", "c)", "d)"]], ids=["dots", "dashes", "numbers", "letters"])
def test_a_list_on_numbered_lines_is_not_in_columns(tmp_path, marks):
    page = Page()
    for number, mark in enumerate(marks):
        page.text(70, 100 + number * 14, str(number + 1), 7).text(100, 100 + number * 14, mark, 11).text(124, 100 + number * 14, PROSE[number], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


CHECKS = ["Freni", "Luci", "Gomme", "Olio", "Tergicristalli", "Batteria"]


@pytest.mark.parametrize("no, words", [(150, 200), (128, 150)], ids=["wide", "narrow"])
@pytest.mark.parametrize("draw, sign", [(Page.text, "×"), (Page.text, "•"), (Page.text, "o"), (Page.text, "-"), (Page.mark, "4")], ids=["cross", "dot", "o", "dash", "drawn"])
@pytest.mark.parametrize("counted", [True, False])
def test_signs_at_two_places_before_the_words_are_in_columns(tmp_path, counted, draw, sign, no, words):  # Si and No: as text they are the same
    page = Page()
    for number, check in enumerate(CHECKS):
        if counted:
            page.text(72, 100 + number * 18, str(number + 1), 11)
        draw(page, no if number in (1, 4) else 110, 100 + number * 18, sign, 11).text(words, 100 + number * 18, check, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("counted", [True, False])
def test_values_in_brackets_before_the_words_are_in_columns(tmp_path, counted):
    page = Page()
    for number, value in enumerate(["(120)", "(135)", "(90)", "(70)"]):
        if counted:
            page.text(72, 100 + number * 18, str(number + 1), 11)
        page.text(110, 100 + number * 18, value, 11).text(200, 100 + number * 18, CHECKS[number], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("counted", [True, False])
@pytest.mark.parametrize("items", [
    [(100, "•", 118), (118, "o", 136), (118, "o", 136), (118, "o", 136), (100, "•", 118), (100, "•", 118)],  # each level moves its words too
    [(100, "1.", 118), (118, "1)", 136), (118, "2)", 136), (118, "3)", 136), (100, "2.", 118), (100, "3.", 118)],
    [(106, "8.", 130), (106, "9.", 130), (100, "10.", 130), (100, "11.", 130), (100, "12.", 130)],  # aligned on the right
    [(108, "i.", 130), (105, "ii.", 130), (102, "iii.", 130), (103, "iv.", 130)],
], ids=["dots of two levels", "numbers of two levels", "numbers on the right", "roman"])
def test_a_list_whose_marks_are_not_one_under_the_other_is_not_in_columns(tmp_path, items, counted):
    page = Page()
    for number, (place, mark, words) in enumerate(items):
        if counted:
            page.text(70, 100 + number * 14, str(number + 1), 7)
        page.text(place, 100 + number * 14, mark, 11).text(words, 100 + number * 14, PROSE[number % 4], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("place", [110, 150], ids=["all si", "all no"])
@pytest.mark.parametrize("draw, sign", [(Page.text, "×"), (Page.text, "o"), (Page.mark, "4")], ids=["cross", "o", "drawn"])
@pytest.mark.parametrize("counted", [True, False])
def test_signs_under_a_heading_of_their_own_are_in_columns(tmp_path, counted, draw, sign, place):  # as text no one knows which heading
    page = Page().text(107, 82, "Si", 11).text(146, 82, "No", 11).text(200, 82, "Controllo", 11)
    if counted:
        page.text(72, 82, "N.", 11)
    for number, check in enumerate(CHECKS):
        if counted:
            page.text(72, 100 + number * 18, str(number + 1), 11)
        draw(page, place, 100 + number * 18, sign, 11).text(200, 100 + number * 18, check, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("above", [
    [(72, "Ecco le cose da portare con te")],
    [(72, "1.2"), (100, "Le cose da portare")],  # the number of a section, set apart from its title
    [(72, "3"), (100, "Le cose da portare")],
    [(72, "A."), (100, "Le cose da portare")],
], ids=["prose", "section", "chapter", "letter"])
@pytest.mark.parametrize("sign", ["•", "o", "-"])
def test_a_list_under_a_title_is_not_in_columns(tmp_path, sign, above):
    page = Page()
    for place, words in above:
        page.text(place, 82, words, 11)
    for number, check in enumerate(CHECKS):
        page.text(74, 100 + number * 18, sign, 11).text(100, 100 + number * 18, check, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("mark", ["•", "o", "-", "a)"])
@pytest.mark.parametrize("number", ["1.", "A."])
def test_a_list_under_a_numbered_title_on_its_words_is_not_in_columns(tmp_path, number, mark):  # the indents of a word processor
    page = Page().text(72, 82, number, 11).text(112, 82, "Cosa portare", 11)
    for line, check in enumerate(CHECKS):
        sign = f"{'abcdef'[line]})" if mark == "a)" else mark
        page.text(90, 100 + line * 18, sign, 11).text(112, 100 + line * 18, check, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("numbers", [[42, 41, 40, 39], [2, 5, 9, 14]], ids=["counted down", "with gaps"])
@pytest.mark.parametrize("end", [".", ")"])
def test_a_list_whose_numbers_do_not_count_up_is_not_in_columns(tmp_path, end, numbers):
    page = Page()
    for line, number in enumerate(numbers):
        page.text(72, 100 + line * 18, f"{number}{end}", 11).text(108, 100 + line * 18, CHECKS[line], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("no", [146, 105], ids=["si and no", "all si"])
@pytest.mark.parametrize("tick", ["(x)", "(X)", "x)", "(v)"])
@pytest.mark.parametrize("counted", [True, False])
def test_ticks_typed_as_a_letter_in_brackets_are_in_columns(tmp_path, counted, tick, no):  # the letter of a list goes on, a tick repeats
    page = Page().text(105, 82, "Si", 11).text(146, 82, "No", 11).text(200, 82, "Controllo", 11)
    for line, check in enumerate(CHECKS):
        if counted:
            page.text(72, 100 + line * 18, str(line + 1), 11)
        page.text(no if line in (1, 4) else 105, 100 + line * 18, tick, 11).text(200, 100 + line * 18, check, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("values", [(12, 13, 20, 31), (1, 2, 1, 2), (12, 13, 14, 15)], ids=["some count", "small", "all count"])
def test_values_in_brackets_at_two_places_before_the_words_are_in_columns(tmp_path, values):  # which year is lost as text
    page = Page().text(100, 82, "2024", 11).text(146, 82, "2025", 11).text(200, 82, "Voce", 11)
    for line, value in enumerate(values):
        page.text(146 if line % 2 else 100, 100 + line * 18, f"({value})", 11).text(200, 100 + line * 18, CHECKS[line], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("title, marks", [
    ("(1)", "••••"), ("(1)", ["(a)", "(b)", "(c)", "(d)"]), ("a)", ["i)", "ii)", "iii)", "iv)"]), ("1.", ["1.", "2.", "3.", "4."]),
])  # fmt: skip
def test_the_levels_of_a_numbering_with_their_words_at_one_place_are_not_in_columns(tmp_path, title, marks):
    page = Page().text(72, 82, title, 11).text(120, 82, "Cosa portare", 11)
    for line, mark in enumerate(marks):
        page.text(92, 100 + line * 18, mark, 11).text(120, 100 + line * 18, CHECKS[line], 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


def test_ticks_between_a_count_and_words_are_in_columns(tmp_path):
    page = Page()
    for number, words in enumerate(["Sedie", "Tavoli", "Lampade", "Armadi"]):
        page.text(72, 100 + number * 18, str(number + 1), 11).mark(110, 100 + number * 18, "48"[number % 2], 11).text(124, 100 + number * 18, words, 11)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"  # as text the ticks would be lost


def test_a_mark_taller_than_its_line_does_not_move_it_over_the_one_above(tmp_path):
    page = Page().text(72, 100, "Servizi compresi", 10)
    for number, words in enumerate(["Fatture", "Scadenze", "Report"]):
        page.text(72, 113 + number * 13, words, 10).mark(305, 113 + number * 13, "4", 12 if number else 26)
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


def test_a_mark_between_two_lines_does_not_hide_the_columns(tmp_path):
    page = Page()
    for number in range(3):
        page.text(72, 100 + number * 40, "Torino").text(300, 100 + number * 40, "Roma").mark(200, 120 + number * 40, "l")
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


def test_rows_of_marks_alone_are_in_columns(tmp_path):
    page = Page().text(200, 80, "Base")
    for number in range(3):
        page.mark(205, 120 + number * 24, "4").mark(305, 120 + number * 24, "8").mark(405, 120 + number * 24, "4")
    assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has text in columns"


@pytest.mark.parametrize("size", [6, 18])
def test_a_list_with_marks_of_another_size_is_not_in_columns(tmp_path, size):
    page = Page()
    for number, words in enumerate(PROSE):
        page.mark(72, 100 + number * 18, "l", size).text(100, 100 + number * 18, words)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


@pytest.mark.parametrize("code", ["4", "l"])
def test_a_list_marked_with_a_symbol_font_is_not_in_columns(tmp_path, code):
    page = Page()
    for number, words in enumerate(PROSE):
        page.mark(72, 100 + number * 18, code).text(100, 100 + number * 18, words)
    assert choose(made(tmp_path, pdf([page]))).rule == "only running text"


SYMBOL_MT = DESCRIBED.format("SymbolMT").replace("52", "183") + "/Encoding<</Type/Encoding/Differences[183/uniF0B7]>>"
DECLARED_TICK = "/BaseFont/ZapfDingbats/Encoding<</Type/Encoding/Differences[183/uni2714]>>"


@pytest.mark.parametrize("draw, symbols, seen", [(Page.mark, SYMBOL_MT, "•"), (Page.mark, DECLARED_TICK, "✔"), (Page.text, "", "·")], ids=["symbol", "tick", "middle dot"])
def test_a_list_is_not_in_columns_whatever_its_mark(tmp_path, draw, symbols, seen):
    page, items = Page(), ["Fatture", "Preventivi", "Scadenze", "Report"]
    for number, words in enumerate(items):
        draw(page, 72, 100 + number * 18, "·").text(90, 100 + number * 18, words)
    ref = made(tmp_path, pdf([page], symbols=symbols))
    assert choose(ref).rule == "only running text"
    assert extract(ref, TEXT).content.splitlines() == [f"{seen} {words}" for words in items]


@pytest.mark.parametrize(
    "symbols",
    [
        "/BaseFont/Symbol",
        "/BaseFont/Symbol/Encoding/WinAnsiEncoding",  # Symbol has a code of its own, whatever is said
        "/BaseFont/Symbol/Encoding<</Type/Encoding/Differences[52/four]>>",
        DESCRIBED.format("ABCDEF+SymbolMT").replace("52", "109"),
    ],
    ids=["bare", "named", "differences", "subset"],
)
def test_greek_letters_of_the_symbol_font_are_read_as_such(symbols):
    page = Page().text(72, 100, "Dose: 5").mark(125, 100, "m").text(133, 100, "g").mark(72, 130, "a").mark(72, 160, "\u00b1").mark(72, 190, "4")
    [text] = Pdf(pdf([page], symbols=symbols)).texts([1])
    assert text.splitlines() == ["Dose: 5 \u00b5g", "α", "±", "4"]


def test_a_character_of_the_symbol_font_that_the_file_declares_is_the_one_declared():
    symbols = "/BaseFont/Symbol/Encoding<</Type/Encoding/Differences[109/beta]>>"
    [text] = Pdf(pdf([Page().mark(72, 100, "m").mark(72, 130, "a")], symbols=symbols)).texts([1])
    assert text == "β\nα"


def test_a_symbol_font_in_the_file_that_says_its_own_code_is_believed():
    symbols = DESCRIBED.format("ABCDEF+Symbol").replace("/Flags 4", "/Flags 4/FontFile 4 0 R")
    data = pdf([Page().mark(72, 100, "m")], symbols=symbols, font=b"/Encoding 256 array dup 109 /beta put readonly def")
    assert next(Pdf(data).texts([1])) == "β"


def test_the_code_of_the_symbol_font_is_the_one_the_other_library_knows():
    codes = [code for code in (*range(0x21, 0x7F), *range(0xA0, 0xFF)) if code != 0xF0]
    page = Page()
    for number, code in enumerate(codes):
        page.marks.append(b"BT /F2 8 Tf 72 %d Td <%02x> Tj ET" % (830 - number * 4, code))
    data = pdf([page], symbols="/BaseFont/Symbol")
    ours = "".join(next(Pdf(data).texts([1])).split())
    theirs = "".join(pypdfium2.PdfDocument(data)[0].get_textpage().get_text_range().split())
    assert len(ours) == len(theirs) == len(codes)
    differ = {code for code, one, other in zip(codes, ours, theirs) if one != other and not "\ue000" <= other < "\uf900"}
    assert differ == {0xE1, 0xF1}  # the two angle brackets, which have two codes in Unicode


@pytest.mark.parametrize("first, rule", [("o", "only running text"), ("A", "page 1 has text in columns")])  # Word marks the second level of a list with an o
def test_of_the_lone_letters_only_the_o_is_the_mark_of_a_list(tmp_path, first, rule):
    page = Page()
    for number, words in enumerate(["Fatture", "Preventivi", "Scadenze", "Report"]):
        page.text(72, 100 + number * 18, first, 10).text(92, 100 + number * 18, words, 10)
    assert choose(made(tmp_path, pdf([page]))).rule == rule


@pytest.mark.parametrize("name, seen", [("uni2714", " ✔"), ("uni2192", " →"), ("uni25A0", " ■"), ("uni25CF", " ●"), ("u1F5F9", " \U0001f5f9"), ("uniF034", ""), ("uF0034", ""), ("fi", "")])
def test_a_mark_the_file_says_the_meaning_of_is_kept(name, seen):  # not a private sign, nor a letter
    symbols = f"/BaseFont/ZapfDingbats/Encoding<</Type/Encoding/Differences[52/{name}]>>"
    [text] = Pdf(pdf([Page().text(72, 160, "Figli a carico:").mark(190, 160, "4")], symbols=symbols)).texts([1])
    assert text == "Figli a carico:" + seen


@pytest.mark.parametrize("code", ["\u2022", "§", "×", "·"])
@pytest.mark.parametrize("declared", ["/WinAnsiEncoding", "<</Type/Encoding/Differences[149/uni2022 167/uni00A7 183/uni00B7 215/uni00D7]>>"], ids=["undeclared", "declared"])
def test_a_common_sign_does_not_tell_what_a_mark_is(code, declared):  # the bare code of another mark comes as the same sign
    symbols = DESCRIBED.format("Wingdings-Regular").replace("FirstChar 52/LastChar 52", "FirstChar 149/LastChar 149") + "/Encoding" + declared
    [text] = Pdf(pdf([Page().text(72, 160, "Figli a carico:").mark(190, 160, code)], symbols=symbols)).texts([1])
    assert text == "Figli a carico:"


def test_what_is_typed_over_a_page_with_the_box_of_its_parent_is_seen_whole():
    data = pdf([Page().type(190, 160, "ANNA VERDI")], corner=(0, 1000), inherited=True)
    assert darkness(data) == darkness(pdf([Page().text(192, 160, "ANNA VERDI")])) > 0


def darkness(data):
    """How many dark points the image shown to the model has where the name goes."""
    with Image.open(io.BytesIO(Pdf(data).draw(1).data)) as shown:
        scale = shown.width / 595
        return sum(shown.convert("L").crop([round(side * scale) for side in (192, 148, 388, 164)]).histogram()[:128])


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("corner", [(0, 0), (300, -421)])
def test_what_is_typed_out_of_sight_is_not_read(corner, rotate):
    left, low = corner
    form = Page().text(72, 400, "Dentro").type(190, 400, "ANNA").type(190, 700, "FUORI").type(72, 440, "NASCOSTO", hidden=True)
    data = pdf([form], corner=corner, crop=f"{50 + left} {300 + low} {500 + left} {600 + low}", rotate=rotate)
    [text] = Pdf(data).texts([1])
    assert sorted("".join(text.split())) == sorted("DentroANNA")  # of a turned page the letters come in another order


# The setting `text`: the automatic choice prefers the free Reading of ruled tables.

REBUILT = "a table with borders, rebuilt from its text"
NOT_REBUILT = "a table that its text cannot rebuild"
BESIDE = "words beside a table"


def merged(**options):
    return grid([AREA[0], ["Nord e Sud", "", "4"], AREA[2]], without=[("before", 1, 1)], **options)


def preferred(tmp_path, *pages):
    return choose(made(tmp_path, pdf(list(pages))), ruled_tables=TEXT)


def in_columns(page, y):
    for number in range(6):
        page.text(72, y + number * 14, "colonna di sinistra con testo", 10)
        page.text(330, y + number * 14, "colonna di destra con testo", 10)
    return page


def test_the_structured_document_is_read_for_free():
    provider = pages_answered("no")
    result = extract(fixture("tabella.pdf"), provider=provider, ruled_tables=TEXT)
    assert (result.mode_used, result.rule) == (TEXT, f"page 1 has {REBUILT}")
    assert TABLE in result.content and provider.requests == []
    assert result.cost_hint.requests == 0
    assert choose(fixture("tabella.pdf"), ruled_tables=TEXT) == Choice(TEXT, f"page 1 has {REBUILT}", 1)


def test_the_textual_choice_names_the_first_page_with_a_table(tmp_path):
    choice = preferred(tmp_path, prose(PROSE), grid(AREA), grid(AREA))
    assert choice == Choice(TEXT, f"page 2 has {REBUILT}", 2)


def test_a_table_that_cannot_be_rebuilt(tmp_path):
    choice = preferred(tmp_path, prose(PROSE), merged())
    assert choice == Choice(VISUAL, f"page 2 has {NOT_REBUILT}", 2, (1, 2))


def test_a_double_line_that_the_upright_borders_do_not_cross(tmp_path):
    page = grid(AREA[1:], y=129, page=grid(AREA[:1]))  # the row of the headings ends at 124
    assert preferred(tmp_path, page) == Choice(VISUAL, f"page 1 has {NOT_REBUILT}", 1, (1,))


def test_a_double_line_beside_merged_cells(tmp_path):
    page = grid([["Totale", "", "11"], ["Media", "", "5"]], y=177, page=grid(AREA), without=[("before", 0, 1), ("before", 1, 1)])
    assert preferred(tmp_path, page) == Choice(VISUAL, f"page 1 has {NOT_REBUILT}", 1, (1,))


def test_two_single_rows_near_each_other_are_no_table(tmp_path):
    assert preferred(tmp_path, grid(AREA[1:2], y=129, page=grid(AREA[:1]))).mode is TEXT


def test_columns_with_no_line_between_them(tmp_path):
    rows = [["Area", "Gen", "Feb"], ["Nord", "120", "135"], ["Sud", "", "110"], ["Est", "70", "90"]]
    choice = preferred(tmp_path, grid(rows, without=[("before", row, 2) for row in range(len(rows))]))
    assert choice == Choice(VISUAL, f"page 1 has {NOT_REBUILT}", 1, (1,))


def test_one_page_that_does_not_pass_makes_all_visual(tmp_path):
    provider = pages_answered("uno", "due", "tre")
    ref = made(tmp_path, pdf([grid(AREA), merged(), grid(AREA)]))
    result = extract(ref, provider=provider, ruled_tables=TEXT)
    assert (result.mode_used, result.rule) == (VISUAL, f"page 2 has {NOT_REBUILT}")
    assert len(provider.requests) == 3


BESIDES = {
    "words": lambda: grid(AREA).text(420, 140, "vedi nota"),
    "a mark": lambda: grid(AREA).mark(420, 140, "4"),
    "another table": lambda: grid([["a", "b"], ["c", "d"]], x=420, width=50, page=grid(AREA)),
    "a single row": lambda: grid([["a", "b"]], x=420, width=50, page=grid(AREA)),
}


@pytest.mark.parametrize("draw", BESIDES.values(), ids=BESIDES)
def test_something_beside_a_table(tmp_path, draw):
    choice = preferred(tmp_path, draw())
    assert (choice.mode, choice.rule) == (VISUAL, f"page 1 has {BESIDE}")


def test_a_table_not_rebuilt_is_said_before_what_is_beside_one(tmp_path):
    page = merged(y=300, page=grid(AREA).text(420, 140, "nota"))
    assert preferred(tmp_path, page).rule == f"page 1 has {NOT_REBUILT}"


NOT_BESIDE = {
    "a line close over and under": lambda: grid(AREA).text(420, 91, "Sopra").text(420, 184, "Sotto"),
    "a line that grazes the border": lambda: grid(AREA).text(100, 99, "Sopra"),
    "a single row away": lambda: grid([["a", "b"]], y=300, page=grid(AREA)),
}


@pytest.mark.parametrize("draw", NOT_BESIDE.values(), ids=NOT_BESIDE)
def test_what_is_over_or_under_a_table_is_not_beside_it(tmp_path, draw):
    assert preferred(tmp_path, draw()).rule == f"page 1 has {REBUILT}"


@pytest.mark.parametrize(
    ("draw", "why"),
    [
        (lambda: in_columns(grid(AREA), 300), "page 1 has text in columns"),
        (lambda: grid(AREA).image(picture(["x"]), 72, 300, 450, 350), "images fill over a fifth of page 1"),
    ],
    ids=["columns", "images"],
)
def test_the_rest_of_the_page(tmp_path, draw, why):
    choice = preferred(tmp_path, draw())
    assert (choice.mode, choice.rule) == (VISUAL, why)


def test_with_the_default_nothing_more_is_looked_at(tmp_path, monkeypatch):
    def looked(*args):
        raise AssertionError("the tables were looked at")

    monkeypatch.setattr(pdf_tables, "pieces", looked)
    for page in (grid(AREA), merged()):
        assert choose(made(tmp_path, pdf([page]))).rule == "page 1 has a table"


@pytest.mark.parametrize(
    ("name", "mode", "why"),
    [
        ("lineare.pdf", TEXT, "only running text"),
        ("appunti.png", VISUAL, "it is an image"),
        ("scansione.pdf", VISUAL, "page 1 is an image without text"),
        ("tabella.pdf", TEXT, f"page 1 has {REBUILT}"),
        ("senza-bordi.pdf", VISUAL, "page 1 has text in columns"),
        ("figura.pdf", VISUAL, "images fill over a fifth of page 1"),
    ],
)
def test_the_automatic_choice_that_prefers_the_free_reading(name, mode, why):
    choice = choose(fixture(name), ruled_tables=TEXT)
    assert (choice.mode, choice.rule) == (mode, why)


def test_pages_already_paid(tmp_path):
    readings = Readings(tmp_path / "r")
    extract(fixture("tabella.pdf"), provider=pages_answered(TABLE), model="m", readings=readings)
    provider = pages_answered("no")
    options = {"provider": provider, "model": "m", "readings": readings}
    free = extract(fixture("tabella.pdf"), ruled_tables=TEXT, **options)
    assert (free.mode_used, free.content) == (TEXT, f"Vendite per area\n\n{TABLE}")
    paid = extract(fixture("tabella.pdf"), ruled_tables=VISUAL, **options)
    assert (paid.mode_used, paid.content, paid.cost_hint.kept) == (VISUAL, TABLE, True)
    assert provider.requests == []


def test_asked_by_name(tmp_path):
    provider = pages_answered("letto")
    ref = made(tmp_path, pdf([grid(AREA)]))
    result = extract(ref, VISUAL, provider=provider, ruled_tables=TEXT)
    assert (result.mode_used, result.rule, len(provider.requests)) == (VISUAL, "as asked", 1)
    for setting in (VISUAL, TEXT):
        assert extract(ref, TEXT, ruled_tables=setting).content == AREA_TEXT


def test_an_empty_box_beside_a_table(tmp_path):
    assert preferred(tmp_path, grid([["", ""]], x=420, width=50, page=grid(AREA))).rule == f"page 1 has {BESIDE}"


def left_over(page=None, *, y=100):
    """The last row of a table, alone, with a tick where the third value was."""
    return grid([["Est", "Ugo", ""]], y=y, page=page).mark(300, y + 16, "4")


@pytest.mark.parametrize("page", [left_over(), grid(AREA, y=300, page=left_over())], ids=["alone", "over another table"])
def test_a_last_row_that_cannot_be_rebuilt(tmp_path, page):
    choice = preferred(tmp_path, grid(AREA), page)
    assert choice == Choice(VISUAL, f"page 2 has {NOT_REBUILT}", 2, (1, 2))


@pytest.mark.parametrize(
    ("pages", "why"),
    [
        ([left_over()], "only running text"),
        ([prose(PROSE), left_over()], "only running text"),
        ([grid([["a", "b", "c"]]), left_over()], "only running text"),
        ([grid(AREA), grid([["Est", "Ugo", "3"]])], f"page 1 has {REBUILT}"),
        ([grid(AREA), grid([[""]]).mark(100, 116, "4")], f"page 1 has {REBUILT}"),
        ([grid(AREA), left_over(prose(PROSE[:2]), y=300)], f"page 1 has {REBUILT}"),
        ([grid(AREA), left_over(grid([["a", "b", "c"]]), y=300)], f"page 1 has {REBUILT}"),
    ],
    ids=["no table before", "prose before", "only single rows", "a row rebuilt", "one column", "lines over it", "not first"],
)
def test_a_single_row_that_changes_nothing(tmp_path, pages, why):
    assert preferred(tmp_path, *pages).rule == why


BESIDE_LEFT_OVER = {
    "a word": lambda page: page.text(430, 116, "provvisorio"),
    "a mark": lambda page: page.mark(430, 116, "4"),
    "a box": lambda page: grid([["x", "y"]], x=430, width=50, page=page),
}


@pytest.mark.parametrize("beside", BESIDE_LEFT_OVER.values(), ids=BESIDE_LEFT_OVER)
def test_something_beside_a_last_row(tmp_path, beside):
    choice = preferred(tmp_path, grid(AREA), beside(grid([["Est", "Ugo", "3"]])))
    assert choice == Choice(VISUAL, f"page 2 has {BESIDE}", 2, (1, 2))
    assert preferred(tmp_path, prose(PROSE), beside(grid([["Est", "Ugo", "3"]]))).rule == "only running text"


def boxed(cells, *, over=("Est", "Ugo", "3"), gap=5, without=()):
    """A last row, alone, and a row with borders of its own under it."""
    return grid([cells], y=124 + gap, page=grid([list(over)]), without=without)


BOXED = {
    "the same columns": lambda: boxed(["Totale", "", "11"]),
    "merged cells": lambda: boxed(["Totale", "", "11"], without=[("before", 0, 1)]),
    "two totals": lambda: grid([["Media", "", "5"]], y=158, page=boxed(["Totale", "", "11"])),
}


@pytest.mark.parametrize("draw", BOXED.values(), ids=BOXED)
def test_a_total_boxed_under_a_last_row(tmp_path, draw):
    choice = preferred(tmp_path, grid(AREA), draw())
    assert choice == Choice(VISUAL, f"page 2 has {NOT_REBUILT}", 2, (1, 2))


def test_a_total_boxed_under_a_last_row_asked_by_name(tmp_path):
    ref = made(tmp_path, pdf([grid(AREA, bold=(0,)), boxed(["Totale", "", "11"])]))
    [_, second] = extract(ref, TEXT, ruled_tables=TEXT).pages
    assert second.text == "| Area | Capo | Persone |\n|---|---|---|\n| Est | Ugo | 3 |\n\nTotale 11"


@pytest.mark.parametrize(
    "pages",
    [
        lambda: [prose(PROSE), boxed(["Totale", "", "11"])],
        lambda: [grid(AREA), boxed(["Totale", "", "11"], gap=9)],
        lambda: [grid(AREA), boxed(["Fine", "", ""], without=[("before", 0, 1), ("before", 0, 2)])],
        lambda: [grid(AREA), grid([["Totale", "", "11"]], y=329, page=grid([["Est", "Ugo", "3"]], y=300, page=prose(PROSE[:2])))],
    ],
    ids=["no table before", "further away", "a box of one cell", "lines over them"],
)
def test_a_box_under_a_single_row_that_changes_nothing(tmp_path, pages):
    assert preferred(tmp_path, *pages()).mode is TEXT


def merged_row(cells, before, *, page=None, x=72):
    """The last row of a table, alone, with the border before column `before` left out."""
    return grid([cells], x=x, page=page, without=[("before", 0, before)])


MERGED_ROWS = {
    "the first two": lambda: [grid(AREA), merged_row(["Totale", "", "11"], 1)],
    "the last two": lambda: [grid(AREA), merged_row(["Totale", "undici", ""], 2)],
    "under a header, moved by 2 points": lambda: [grid(AREA), merged_row(["Totale", "", "11"], 1, page=Page().text(72, 60, "Elenco"), x=74)],
    "after another row left over": lambda: [grid(AREA), grid([["Est", "Ugo", "3"]]), merged_row(["Totale", "", "11"], 1)],
    "two of them": lambda: [grid(AREA), grid([["Totale", "", "11"], ["Media", "", "5"]], without=[("before", 0, 1), ("before", 1, 1)])],
}


@pytest.mark.parametrize("draw", MERGED_ROWS.values(), ids=MERGED_ROWS)
def test_a_last_row_with_merged_cells(tmp_path, draw):
    pages = draw()
    choice = preferred(tmp_path, *pages)
    assert (choice.mode, choice.rule) == (VISUAL, f"page {len(pages)} has {NOT_REBUILT}")


def under(page):
    """The page with two lines of text under what it has."""
    return page.text(72, 300, PROSE[0]).text(72, 318, PROSE[1])


def narrower():
    """Another table, whose borders all fall on those of the first."""
    return grid([["Voce", "", "Ore"], ["Porta", "", "3"]], without=[("before", 0, 1), ("before", 1, 1)])


NOT_MERGED = {
    "a header with borders of its own": lambda: [grid(AREA), grid([["Rev 3", "Pag. 2"]], width=165)],
    "another table, with borders of its own": lambda: [grid(AREA), grid([["Voce", "Ore"], ["Porta", "3"]], width=165)],
    "one cell as wide as the table": lambda: [grid(AREA), grid([["Fine dell'elenco"]], width=330)],
    "another table, with text between the two": lambda: [under(grid(AREA)), narrower()],
    "another table, after a page of text": lambda: [grid(AREA), prose(PROSE), narrower()],
    "another table, with text under a row left over": lambda: [grid(AREA), under(grid([["Est", "Ugo", "3"]])), narrower()],
    "no table before": lambda: [prose(PROSE), merged_row(["Totale", "", "11"], 1), grid(AREA)],
    "lines over it": lambda: [grid(AREA), grid([["Totale", "", "11"]], y=300, page=prose(PROSE[:2]), without=[("before", 0, 1)])],
}


@pytest.mark.parametrize("draw", NOT_MERGED.values(), ids=NOT_MERGED)
def test_a_single_row_that_is_no_merged_last_row(tmp_path, draw):
    assert preferred(tmp_path, *draw()).mode is TEXT


def test_a_page_that_is_not_asked_parts_two_tables(tmp_path):
    ref = made(tmp_path, pdf([grid(AREA), prose(PROSE), narrower()]), pages=[1, 3])
    assert choose(ref, ruled_tables=TEXT) == Choice(TEXT, f"page 1 has {REBUILT}", 1)
    assert "| Voce | Ore |" in extract(ref, ruled_tables=TEXT).content


def open_above(page=None, *, y=100, sides=(0, 1, 2, 3), cells=("Est", "Ugo", "3")):
    """The last row of a table, with borders under it and at its sides, but none above."""
    without = [("over", 0, column) for column in range(3)] + [("before", 0, column) for column in range(4) if column not in sides]
    return grid([list(cells)], y=y, page=page, without=without)


def drawn_as_rectangles():
    page = Page()
    for column, words in enumerate(["Est", "Ugo", "3"]):
        page.text(80 + column * 110, 116, words).box(72 + column * 110, 100, 0.5, 24)
    return page.box(402, 100, 0.5, 24).box(72, 124, 330.5, 0.5)


OPEN_ROWS = {
    "alone": open_above,
    "under a header": lambda: open_above(Page().text(72, 60, "Elenco")),
    "one value": lambda: open_above(cells=("", "", "3")),
    "no outer borders": lambda: open_above(sides=(1, 2)),
    "thin rectangles": drawn_as_rectangles,
    "over another table": lambda: grid(AREA, y=300, page=open_above()),
    "on a background": lambda: open_above(Page().box(0, 0, 595, 842, 1)),
}


@pytest.mark.parametrize("draw", OPEN_ROWS.values(), ids=OPEN_ROWS)
def test_a_last_row_with_no_border_above(tmp_path, draw):
    choice = preferred(tmp_path, grid(AREA), draw())
    assert choice == Choice(VISUAL, f"page 2 has {NOT_REBUILT}", 2, (1, 2))


def framed(lines):
    """A page of text with a frame around it, of four lines."""
    return lines.line(50, 50, 545, 50).line(50, 800, 545, 800).line(50, 50, 50, 800).line(545, 50, 545, 800)


def on_white(lines):
    page = prose(lines)
    page.marks.insert(0, Page().box(0, 0, 595, 842, 1).marks[0])
    return page


NO_OPEN_ROW = {
    "a rule in the margin": lambda: prose(PROSE).line(60, 50, 60, 800),
    "a rule on a background": lambda: on_white(PROSE).line(60, 50, 60, 800),
    "a frame": lambda: framed(prose(PROSE)),
    "words struck out": lambda: prose(PROSE).box(100, 85, 60, 1),
    "lines over it": lambda: open_above(prose(PROSE[:2]), y=300),
    "a table lower on the page": lambda: grid(AREA, y=300, page=prose(PROSE)),
}


@pytest.mark.parametrize("draw", NO_OPEN_ROW.values(), ids=NO_OPEN_ROW)
def test_upright_lines_that_are_no_last_row(tmp_path, draw):
    assert preferred(tmp_path, grid(AREA), draw()).rule == f"page 1 has {REBUILT}"


def test_a_row_with_no_border_above_without_a_table_before(tmp_path):
    assert preferred(tmp_path, prose(PROSE), open_above()).rule == "only running text"
