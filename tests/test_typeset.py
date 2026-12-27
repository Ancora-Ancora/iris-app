"""A Markdown text drawn as a PDF or a DOCX: nothing lost, nothing opened, nothing outside the page."""

from __future__ import annotations

import base64
import getpass
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import docx
import markdown_it
import pdfplumber
import pypdfium2
import pytest
import reportlab
from docx.oxml.ns import qn
from docx.table import Table
from reportlab.platypus import Paragraph

from iris.harness import typeset as module
from iris.harness.typeset import NotDrawable, typeset

FIXTURE = (Path(__file__).parent / "fixtures" / "typeset" / "ogni-elemento.md").read_text(encoding="utf-8")
FORMATS = ["pdf", "docx"]
both = pytest.mark.parametrize("format", FORMATS)

# The texts of the fixture, in its order.
TEXTS = [
    "Riepilogo di marzo",
    "La relazione è pronta: costa 1.250 € → perché i prezzi sono saliti, dice Marta, e il comando è iris --aiuto.",
    "Attività svolte", "Chiamate ai fornitori", "Ordini", "Carta e toner", "Sedie", "Modello con braccioli",
    "Una voce molto lunga, che continua oltre la fine della riga", "sotto il segno della voce.",
    "Da finire", "Contare le scatole", "Scrivere al magazzino", "Chiedere il listino", "Confrontare gli sconti",
    "Un secondo paragrafo della stessa voce.", "Archiviare", "Un altro elenco riprende dal numero cinque:",
    "Quinta cosa", "Sesta cosa", "Prezzi", "Articolo", "Quantità", "Prezzo", "Carta", "40", "180 €",
    "Toner nero", "6", "420 €", "Sedia con un nome lungo che va", "650 €", "Citazioni",
    "Il venerdì l'ufficio chiude prima.", "Così dice la circolare.", "Vale anche per il magazzino", "Codice", "python",
    "def totale(righe):", "return sum(r.prezzo for r in righe)", "# → euro", "rientrato = True",
    'Vedi il listino (http://esempio.it/listino "Listino 2026"), http://esempio.it oppure info@esempio.it.',
    "Una riga nuova con ~~vecchio~~ e <b>grassetto</b>.", "Foto del magazzino", "[ ] da fare", "[x] fatto",
]  # fmt: skip


def in_docx(data):
    """The text of the paragraphs and of the cells, in the order of the document."""
    found = []
    for part in docx.Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(part, Table):
            found += [cell.text for row in part.rows for cell in row.cells]
        else:
            found.append(part.text)
    return "\n".join(found)


def pages(data):
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return [page.extract_text() for page in pdf.pages]


def text_of(markdown, format):
    data = typeset(markdown, format, "senza titolo")
    return "\n".join(pages(data)) if format == "pdf" else in_docx(data)


def flat(text):
    """Without the ends of the lines, that depend on the width of the page."""
    return " ".join(text.split())


def outline(data):
    return [(entry.level, entry.get_title()) for entry in pypdfium2.PdfDocument(data).get_toc()]


def assert_inside(data):
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            for char in page.chars:
                assert 0 <= char["x0"] and char["x1"] <= page.width, char
                assert 0 <= char["top"] and char["bottom"] <= page.height, char


@both
def test_every_element(format):
    text = flat(text_of(FIXTURE, format))
    at = 0
    for expected in TEXTS:
        found = text.find(expected, at)
        assert found >= 0, expected
        at = found + len(expected)


def test_nothing_is_outside_the_page():
    row = "| " + " | ".join(["parola" * 10] * 12) + " |\n"
    wide = row + "|---" * 12 + "|\n" + row
    nested = "".join("  " * level + f"- livello {level} " + "x" * 100 + "\n" for level in range(10))
    code = "```\n" + "c" * 400 + "\n```\n"
    address = f"[qui](http://x.it/{'a' * 300})\n"
    data = typeset("\n\n".join([FIXTURE, wide, code, address, nested]), "pdf", "t")
    assert_inside(data)
    text = "".join("".join(pages(data)).split())
    assert text.count("c" * 60) >= 5 and "livello9" in text


@both
def test_table_of_many_columns(format):
    def row(name):
        return "|" + "|".join(f"{name}{at}" for at in range(70)) + "|\n"

    data = typeset(row("a") + "|-" * 70 + "|\n" + row("b"), format, "t")
    text = "\n".join(pages(data)) if format == "pdf" else in_docx(data)
    assert "b68 | b69" in flat(text)  # more than Word opens: written as text
    row_63 = "|" + "W|" * 63 + "\n"
    data = typeset(row_63 + "|-" * 63 + "|\n" + row_63, format, "t")
    if format == "pdf":
        assert_inside(data)
    else:
        assert len(docx.Document(io.BytesIO(data)).tables[0].columns) == 63


def test_headings():
    markdown = "\n\n".join(f"{'#' * level} Titolo {level}" for level in range(1, 7))
    styles = [p.style.name for p in docx.Document(io.BytesIO(typeset(markdown, "docx", "t"))).paragraphs]
    assert styles == [f"Heading {level}" for level in range(1, 7)]
    assert outline(typeset(markdown, "pdf", "t")) == [(level - 1, f"Titolo {level}") for level in range(1, 7)]
    skipped = "# Uno\n\n### Tre\n\n#### Quattro\n\n## Due\n\n# Fine"
    assert outline(typeset(skipped, "pdf", "t")) == [(0, "Uno"), (1, "Tre"), (2, "Quattro"), (1, "Due"), (0, "Fine")]


def test_a_heading_is_not_left_at_the_foot_of_a_page():
    for lines in range(20, 60):
        found = pages(typeset("riga\n\n" * lines + "# Capitolo\n\nsegue", "pdf", "t"))
        at = next(page for page in found if "Capitolo" in page)
        assert "segue" in at


LISTS = "1. uno\n2. due\n\ntesto\n\n5. cinque\n6. sei\n\naltro\n\n0. zero\n1. poi\n\n<!-- -->\n\n7) sette\n   1. dentro\n"


def test_two_numbered_lists():
    text = text_of(LISTS, "pdf")
    for line in ("1. uno", "2. due", "5. cinque", "6. sei", "0. zero", "1. poi", "7) sette", "1. dentro"):
        assert line in text

    document = docx.Document(io.BytesIO(typeset(LISTS, "docx", "t")))
    numbering = document.part.numbering_part.element
    starts, used = {}, {}
    for paragraph in document.paragraphs:
        properties = paragraph._p.pPr
        if properties is None or properties.numPr is None:
            continue
        number, level = properties.numPr.numId.val, properties.numPr.ilvl.val
        definition = numbering.num_having_numId(number).abstractNumId.val
        [start] = numbering.xpath(
            f'w:abstractNum[@w:abstractNumId="{definition}"]/w:lvl[@w:ilvl="{level}"]/w:start/@w:val'
        )
        starts[paragraph.text], used[paragraph.text] = int(start), number
    assert starts == {
        "uno": 1, "due": 1, "cinque": 5, "sei": 5, "zero": 0, "poi": 0, "sette": 7, "dentro": 1,
    }  # fmt: skip
    assert used["uno"] == used["due"]
    assert len(set(used.values())) == 5
    assert len(numbering.xpath("w:num[preceding::w:abstractNum]")) == len(numbering.num_lst)
    assert not numbering.xpath("w:num/following-sibling::w:abstractNum")  # the schema wants them first


@both
def test_markdown_not_drawn(format):
    text = text_of("~~vecchio~~\n\n- [ ] fare\n\n<b>x</b>\n\n<!-- nota -->", format)
    for written in ("~~vecchio~~", "[ ] fare", "<b>x</b>", "<!-- nota -->"):
        assert written in text


@both
@pytest.mark.parametrize(
    "markdown",
    [
        ">" * 30 + " PERSO",
        "| a | b |\n|---|---|\n| 1 | 2 | PERSO |",
        "> - | a | b |\n>   |---|---|\n>   | 1 | 2 | *PERSO* |",
        "> a\n>\n> | a |\n> |---|\n> > 1 | PERSO |",
        "| a | b |\n|---|---|\n| 1 | | PERSO",
        '[nota]: http://x.it "PERSO"',
        "-     PERSO\n",
        "- ```\n  PERSO\n  ```",
        "- # PERSO",
        "- > PERSO",
        '[a](http://x.it "PERSO")',
        '![a](x.png "PERSO")',
        "[](PERSO)",
        "```PERSO\nx\n```",
        "[![foto](x.png)](http://PERSO)",
        "![![](PERSO)](y.png)",
    ],
)
def test_nothing_is_left_out(markdown, format):
    assert "PERSO" in text_of(markdown, format)


@both
def test_cells_beyond_the_header_join_the_last(format):
    text = text_of("| a | b |\n|---|---|\n| 1 | 2 | tre\\|3 | **quattro** |", format)
    assert "2 | tre|3 | quattro" in text


@pytest.mark.parametrize("markdown", ["- ```\n  codice\n  ```", "-\n- b", "- - dentro", "- | a |\n  |---|\n", "- ***"])
def test_every_item_has_its_marker(markdown):
    assert "•" in text_of(markdown, "pdf")
    document = docx.Document(io.BytesIO(typeset(markdown, "docx", "t")))
    assert document.element.body.xpath(".//w:numPr")


@both
def test_nested_too_deeply(format):
    with pytest.raises(NotDrawable, match="levels"):
        typeset(">" * 3000 + " x", format, "t")


@both
def test_links_and_images(format):
    text = text_of("[testo](http://x.it/a)", format)
    assert "testo (http://x.it/a)" in text
    text = text_of("<http://x.it> e <a@b.it> e [http://y.it/è](http://y.it/è)", format)
    assert text.count("http://x.it") == text.count("a@b.it") == text.count("http://y.it/è") == 1
    assert "mailto" not in text
    assert "http://è.it/perché" in text_of("[a](http://è.it/perché)", format)  # as it is written
    text = text_of("![una foto](x.png)", format)
    assert "una foto" in text and "x.png" not in text
    assert "x.png" in text_of("![](x.png)", format)


@both
@pytest.mark.parametrize("address", ["file:///etc/passwd", "javascript:alert", "data:text/html,x"])
def test_an_address_of_any_kind_is_only_text(address, format):
    text = text_of(f"![una foto]({address}) e [testo]({address})", format)
    assert f"una foto e testo ({address})" in " ".join(text.split())


def test_links_are_not_active():
    markdown = "[testo](http://x.it/a) <http://y.it> [b](javascript:alert)"
    with pdfplumber.open(io.BytesIO(typeset(markdown, "pdf", "t"))) as pdf:
        assert not pdf.annots and not pdf.hyperlinks
    data = typeset(markdown, "docx", "t")
    assert not [r for r in docx.Document(io.BytesIO(data)).part.rels.values() if "hyperlink" in r.reltype]
    assert b"w:hyperlink" not in zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml")


HOSTILE = """![foto segreta](file:///etc/passwd) ![foto remota](http://x.it/a.png)

<script>alert(1)</script>

<img src="file:///etc/passwd"/> <img src="http://x.it/b.png">
"""


@both
def test_hostile_text(format, monkeypatch):
    typeset("prima", format, "t")  # the libraries are imported
    opened = []

    def watch(owner, name):
        real = getattr(owner, name)

        def watched(what, *args, **kwargs):
            opened.append(what)
            return real(what, *args, **kwargs)

        monkeypatch.setattr(owner, name, watched)

    def refused(*args, **kwargs):
        raise AssertionError("no request may leave")

    watch(io, "open")
    watch(os, "open")
    monkeypatch.setattr("builtins.open", io.open)
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    monkeypatch.setattr(socket.socket, "connect", refused)
    data = typeset(HOSTILE, format, "t")
    monkeypatch.undo()

    allowed = [Path(library.__file__).parent for library in (reportlab, docx, markdown_it)] + [module._FONTS]
    for what in opened:
        assert any(Path(what).resolve().is_relative_to(folder) for folder in allowed), what
    text = "\n".join(pages(data)) if format == "pdf" else in_docx(data)
    for written in (
        "foto segreta", "foto remota", "<script>alert(1)</script>",
        '<img src="file:///etc/passwd"/>', '<img src="http://x.it/b.png">',
    ):  # fmt: skip
        assert written in text


@both
def test_markup_of_the_library_is_text(format):
    text = text_of("<font size=40>x</font> &amp; <para>\n\na < b & c\n\n`&lt;br/>`\n\n| <br/> |\n|---|\n", format)
    for written in ("<font size=40>x</font> & <para>", "a < b & c", "&lt;br/>", "<br/>"):
        assert written in text


PLACES = {
    "paragraph": "testo {} qui",
    "heading": "# titolo {}",
    "code": "```\n{}\n```",
    "cell": "| a |\n|---|\n| {} |",
    "image": "![foto {}](x.png)",
    "address": "[a](http://x.it/{})",
}


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("char, code", [("日", "U+65E5"), ("😀", "U+1F600"), ("ש", "U+05E9"), ("ا", "U+0627")])
def test_characters_a_pdf_cannot_hold(char, code, place):
    markdown = PLACES[place].format(char)
    with pytest.raises(NotDrawable) as refusal:
        typeset(markdown, "pdf", "t")
    for part in (char, code, "docx"):
        assert part in str(refusal.value)
    assert char in text_of(markdown, "docx")


@both
@pytest.mark.parametrize("markdown, code", [("a&#8238;b", "U+202E"), ("a&shy;b", "U+00AD")])
def test_characters_that_cannot_be_seen(markdown, code, format):
    with pytest.raises(NotDrawable, match=re.escape(code)):
        typeset(markdown, format, "t")


def test_code_keeps_its_spaces():
    markdown = "```\nse a:\n    b → c\n\n\tcon tab\n```\n\n    x  =  1\n"
    assert "se a:\n    b → c\n\n\tcon tab\nx  =  1" in in_docx(typeset(markdown, "docx", "t"))
    with pdfplumber.open(io.BytesIO(typeset(markdown, "pdf", "t"))) as pdf:
        lines = pdf.pages[0].extract_text_lines()
        chars = "".join(char["text"] for char in pdf.pages[0].chars)
    left = {line["text"]: line["x0"] for line in lines}
    assert left["b → c"] - left["se a:"] == pytest.approx(left["con tab"] - left["se a:"]) == pytest.approx(21.67, abs=0.1)
    assert "x  =  1" in chars


def test_a_character_missing_in_a_font_is_drawn_with_the_plain_one():
    # DejaVu Sans Mono lacks the first; the oblique, the bold and the bold oblique lack the second.
    with pdfplumber.open(io.BytesIO(typeset("`a Ǆ` *b \uf000* **b \uf000**", "pdf", "t"))) as pdf:
        fonts = {char["text"]: char["fontname"].split("+")[1] for char in pdf.pages[0].chars}
    assert fonts["Ǆ"] == fonts["\uf000"] == "DejaVuSans"
    assert fonts["a"] == "DejaVuSansMono"


def properties(data, format):
    if format == "pdf":
        return pypdfium2.PdfDocument(data).get_metadata_dict()
    core = docx.Document(io.BytesIO(data)).core_properties
    names = ("title", "author", "comments", "last_modified_by", "subject", "keywords", "category", "language")
    return {name.capitalize(): getattr(core, name) for name in names}


@both
def test_properties(format):
    def title(markdown, name="il nome"):
        return properties(typeset(markdown, format, name), format)["Title"]

    assert title("prima\n\n#\n\n## Riepilogo *di* marzo\n\n# Altro") == "Riepilogo di marzo"
    assert title("senza titoli") == "il nome"
    assert title("x", "日 😀\x00\u202e") == "日 😀  "
    assert title("# " + "a" * 300) == "a" * 255
    assert title("x", "n" * 300) == "n" * 255

    data = typeset("# Riepilogo", format, "t")
    found = properties(data, format)
    assert found["Author"] == ""
    if format == "docx":
        assert found["Comments"] == found["Last_modified_by"] == ""
        assert found["Language"] == "it-IT"
        core = docx.Document(io.BytesIO(data)).core_properties
        assert core.created.date() == core.modified.date() == datetime.now(timezone.utc).date()
        assert b'w:lang w:val="it-IT"' in zipfile.ZipFile(io.BytesIO(data)).read("word/styles.xml")
    else:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            assert pdf.doc.catalog["Lang"] == b"it-IT"
    for private in (getpass.getuser(), socket.gethostname()):
        assert not [value for value in found.values() if private in value.split()]


def test_pages():
    table = "| Voce | Costo |\n|---|---|\n" + "".join(f"| riga {at} | {at} |\n" for at in range(60))
    data = typeset(table, "pdf", "t")
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            assert (page.width, page.height) == pytest.approx((595.28, 841.89), abs=0.1)
    found = pages(data)
    assert len(found) == 2
    assert [page.split("\n")[-1] for page in found] == ["1", "2"]
    assert all("Voce Costo" in page for page in found)

    document = docx.Document(io.BytesIO(typeset(table, "docx", "t")))
    section = document.sections[0]
    assert (round(section.page_width.mm), round(section.page_height.mm)) == (210, 297)
    assert section.footer._element.xpath(".//w:fldSimple/@w:instr") == ["PAGE"]
    rows = document.tables[0].rows
    assert rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None
    assert rows[1]._tr.trPr is None


@pytest.mark.parametrize("before", [0, 30, 45, 50])
def test_a_row_taller_than_a_page_is_split(before):
    words = " ".join(f"p{at}" for at in range(3000))
    for table in (f"| a | b |\n|---|---|\n| {words} | x |", f"| {words} | b |\n|---|---|\n| y | x |"):
        data = typeset("riga\n\n" * before + table, "pdf", "t")
        assert_inside(data)
        text = "\n".join(pages(data))
        assert [int(number) for number in re.findall(r"\bp(\d+)", text)] == list(range(3000))


def test_the_header_is_once_in_each_page():
    ordinary = "due righe di testo che non stanno in una sola " * 2
    for tall in ("", "| " + "parola " * 2000 + " | x |\n"):
        rows = "".join(f"| {ordinary} | {at} |\n" for at in range(30)) + tall
        found = pages(typeset("| Voce | Costo |\n|---|---|\n" + rows + "| fine | x |\n", "pdf", "t"))
        assert len(found) > 1
        assert [page.count("Voce Costo") for page in found] == [1] * len(found)
        if not tall:  # nor is a row cut, when it fits in the next page
            assert "".join(found).count(ordinary.split(" non")[0]) == 30
            assert not re.match(r"Voce Costo\n(?!due righe|fine)", found[1])


@both
def test_a_layout_that_fails(format, monkeypatch):
    def fails(*args):
        raise RuntimeError("/home/x")

    monkeypatch.setattr(module, f"_{format}", fails)
    with pytest.raises(NotDrawable) as refusal:
        typeset("x", format, "t")
    assert "/home/x" not in str(refusal.value)


def test_libraries_are_imported_when_used():
    code = (
        "import sys, iris.harness.typeset\n"
        "print(sorted({'reportlab', 'docx', 'markdown_it'} & set(sys.modules)))"
    )  # fmt: skip
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_two_at_a_time():
    with ThreadPoolExecutor(4) as pool:
        drawn = list(pool.map(lambda at: typeset(f"{FIXTURE}\n\nnumero {at}", "pdf", "t"), range(8)))
    for at, data in enumerate(drawn):
        assert f"numero {at}" in "\n".join(pages(data))


def test_any_mixture_is_drawn_inside_the_page():
    pieces = [
        "# T\n\n", "- a\n", "  1. b\n", "> c\n", "\n", "| a | b |\n|---|---|\n| 1 | 2 | 3 |\n", "```\nx\n",
        "**", "*", "`", "[a](b)", "![", "<b>", "x" * 90, "parole diverse ", "---\n", "    ", "\\\n", "&amp;", "é€→",
    ]  # fmt: skip
    chance = random.Random(8)
    for _ in range(60):
        markdown = "".join(chance.choices(pieces, k=60))
        assert_inside(typeset(markdown, "pdf", "t"))
        in_docx(typeset(markdown, "docx", "t"))


def drawn_parts(markdown):
    """The paragraphs given to ReportLab for the first block of the text."""
    module._register_fonts()
    parts = module._PdfDrawing().parts(module._Reader(markdown).blocks[0])
    return [part for part in parts if isinstance(part, Paragraph)]


LONG = {
    "hard breaks": "una riga di versi  \n" * 3000 + "fine",
    "short lines": "a\\\n" * 20_000 + "fine",
    "empty lines": "a\\\n" + "\\\n" * 20_000 + "fine",
    "no breaks": "parola dopo parola " * 3000 + "fine",
    "a look for each word": "**a** *b* `c` " * 4000 + "fine",
    "no spaces": "**a**`b`" * 12_000 + "fine",
}


@pytest.mark.parametrize("before", ["", "- ", "> ", "# "])
@pytest.mark.parametrize("name", LONG)
def test_a_long_paragraph_is_drawn_in_pieces(name, before):
    """ReportLab reads again, at each page, all that is left of a paragraph."""
    markdown = before + (LONG[name] if before != "# " else re.sub(r"(  |\\)\n", " ", LONG[name]))
    block = module._Reader(markdown).blocks[0]
    parts = drawn_parts(markdown)
    texts = [part.getPlainText(identify=False) for part in parts]
    assert len(parts) > 1
    assert max(map(len, texts)) <= 20_000
    if "\n" in block.text:
        assert max(map(len, texts)) <= 1000
    assert "".join("".join(texts).split()) == "".join(block.text.split())
    [short] = drawn_parts(before + "a")
    assert parts[0].style.spaceBefore == short.style.spaceBefore
    assert parts[-1].style.spaceAfter == short.style.spaceAfter
    assert {part.style.spaceAfter for part in parts[:-1]} == {part.style.spaceBefore for part in parts[1:]} == {0}
    assert {part.style.leftIndent for part in parts} == {short.style.leftIndent}
    assert [part.bulletText for part in parts] == [short.bulletText] + [None] * (len(parts) - 1)


def test_a_paragraph_of_ordinary_length_is_not_cut():
    for markdown in ("uno  \ndue  \ntre", "parola " * 1400, "- uno\\\n  due", "# titolo " + "a" * 900):
        assert len(drawn_parts(markdown)) == 1


def test_the_lines_of_a_paragraph_in_pieces_are_evenly_spaced():
    markdown = "".join(f"riga {at}\\\n" + "\\\n" * (at % 7 == 0) for at in range(600)) + "fine"
    with pdfplumber.open(io.BytesIO(typeset(markdown, "pdf", "t"))) as pdf:
        assert len(pdf.pages) > 5
        for page in pdf.pages:
            lines = page.extract_text_lines()[:-1]  # the last is the number of the page
            for above, below in zip(lines, lines[1:]):
                empty = re.fullmatch(r"riga (\d+)", above["text"]) and int(above["text"].split()[1]) % 7 == 0
                assert below["top"] - above["top"] == pytest.approx(28 if empty else 14, abs=0.1)


@both
@pytest.mark.parametrize("before", ["", "- ", "> ", "# "])
def test_nothing_is_lost_where_a_paragraph_is_cut(before, format):
    chance = random.Random(9)
    ends = [" ", " ", " "] if before == "# " else [" ", " ", "\\\n", "  \n", "\\\n\\\n"]
    for breaks in (ends, [" "]):
        looks = ("{}", "**{}**", "*{}*", "`{}`", "[{}](x)")
        words = [chance.choice(looks).format(f"w{at}") + chance.choice(breaks) for at in range(3000)]
        data = typeset(before + "".join(words) + "fine", format, "t")
        text = "\n".join(pages(data)) if format == "pdf" else in_docx(data)
        assert [int(number) for number in re.findall(r"\bw(\d+)", text)] == list(range(3000))
        if format == "pdf":
            assert_inside(data)
            assert text.count("•") == (before == "- ")
            assert len(outline(data)) == (before == "# ")


@pytest.mark.parametrize("after", ["", "\n\ntesto", "\n\n# fine", "\n\n| a |\n|---|"])
@pytest.mark.parametrize("words", [250, 600, 1300])
def test_a_heading_taller_than_a_page(words, after):
    """In another process: ReportLab went on for ever with one at the end of the text."""
    code = (
        "import sys; from iris.harness.typeset import typeset\n"
        "sys.stdout.buffer.write(typeset(sys.argv[1], 'pdf', 't'))"
    )  # fmt: skip
    markdown = "prima\n\n# " + " ".join(f"w{at}" for at in range(words)) + after
    done = subprocess.run([sys.executable, "-c", code, markdown], capture_output=True, check=True, timeout=30)
    text = "\n".join(pages(done.stdout))
    assert [int(number) for number in re.findall(r"\bw(\d+)", text)] == list(range(words))
    assert len(outline(done.stdout)) == (2 if "#" in after else 1)


def drawn_apart(texts):
    """The pages of each text, drawn in another process: ReportLab may go on for ever."""
    code = (
        "import base64, json, sys; from iris.harness.typeset import typeset\n"
        "print(json.dumps([base64.b64encode(typeset(text, 'pdf', 't')).decode() for text in json.load(sys.stdin)]))"
    )  # fmt: skip
    done = subprocess.run(
        [sys.executable, "-c", code], input=json.dumps(texts), capture_output=True, text=True, check=True, timeout=60
    )
    return [pages(base64.b64decode(data)) for data in json.loads(done.stdout)]


ROWS = "| Voce | Costo |\n|---|---|\n" + "".join(f"| riga{at} | x |\n" for at in range(80))
CODE = "".join(f"codice{at}\n" for at in range(120))


@pytest.mark.parametrize(
    "under, first",
    [
        ("# Capitolo\n\n" + ROWS, "Capitolo\nVoce Costo\nriga0 x\n"),
        ("# Capitolo\n\n## Parte\n\n" + ROWS, "Capitolo\nParte\nVoce Costo\nriga0 x\n"),
        ("- " + ROWS.replace("\n", "\n  "), "•\nVoce Costo\nriga0 x\n"),
        ("# Capitolo\n\n- " + ROWS.replace("\n", "\n  "), "Capitolo\n•\nVoce Costo\nriga0 x\n"),
        (f"# Capitolo\n\n```\n{CODE}```", "Capitolo\ncodice0\ncodice1\n"),
        (f"# Capitolo\n\n```python\n{CODE}```", "Capitolo\npython\ncodice0\ncodice1\n"),
        (f"# Capitolo\n\n- ```python\n  {CODE.replace(chr(10), chr(10) + '  ')}```", "• python\ncodice0\ncodice1\n"),
        ("# Capitolo\n\n```\nsola\n```", "Capitolo\nsola\n"),
        ("# Capitolo\n\n```\nsola\n\n\n\nfine\n```", "Capitolo\nsola\n"),
    ],
    ids=["table", "two headings", "marker", "heading and marker", "code", "language", "marker and language", "short code", "empty lines"],
)
def test_a_heading_stays_with_the_table_or_the_code_under_it(under, first):
    before = [20, *range(27, 38)]  # paragraphs: with the last ones not even the heading fits
    for lines, found in zip(before, drawn_apart(["prima\n\n" * lines + under for lines in before])):
        [at] = [at for at, page in enumerate(found) if first.split("\n")[0] in page]
        assert first in found[at], lines
        assert at == 0 or found[0].count("prima") >= 28  # it moves only for the first rows, not for all of them
        if lines == 20 and "sola" not in under:
            assert re.search(r"(riga|codice)5\b", found[0])


@pytest.mark.parametrize("before", [0, 1, 25, 33, 37])
@pytest.mark.parametrize("heading", ["# Capitolo", "# Capitolo\n\n## Capitolo\n\n### Capitolo"])
def test_a_heading_before_a_row_that_no_page_can_hold_under_it(before, heading):
    """A row of a bit less than a page, one of more, and a header alike: cut under the heading."""
    sizes = [250, 290, 320, 340, 400, 1000]
    texts = []
    for size in sizes:
        words = " ".join(f"p{at}" for at in range(size))
        for table in (f"| Voce | b |\n|---|---|\n| {words} | x |\n| fine | y |", f"| {words} | b |\n|---|---|\n| fine | y |"):
            texts.append("prima\n\n" * before + heading + "\n\n" + table)
    for text, found in zip(texts, drawn_apart(texts)):
        whole = "\n".join(found)
        size = len(re.findall(r"\bp\d+", text))
        assert [int(number) for number in re.findall(r"\bp(\d+)", whole)][:size] == list(range(size))
        assert "fine y" in whole
        assert all(len(page.split("\n")) > 1 for page in found), "a page with nothing but its number"
        [at] = {at for at, page in enumerate(found) if "Capitolo" in page}
        assert re.search(r"\bp0\b", found[at]), (size, at)


@pytest.mark.parametrize(
    "last",
    ["fine", "# fine", "- fine", "```\nfine\n```", "> fine", "| a |\n|---|\n| fine |", "# titolo\n\n```\nfine\n```"],
    ids=["paragraph", "heading", "item", "code", "quote", "table", "heading and code"],
)
def test_the_last_page_is_never_empty(last):
    """The end of the text goes down the page two points at a time, past its foot."""
    texts = [  # an item takes less room than a paragraph
        "prima\n\n" * (lines - items) + "- x\n" * items + "\n" + last for lines in range(33, 37) for items in range(10)
    ]
    for text, found in zip(texts, drawn_apart(texts)):
        assert "fine" in found[-1], (text.count("prima"), text.count("- x"))
