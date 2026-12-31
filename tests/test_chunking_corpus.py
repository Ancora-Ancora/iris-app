"""The documents, transcriptions and questions of `evals/chunking`, on which ways of cutting are compared."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from iris.harness.multimodal import choose, media_ref
from iris.harness.pdf import Pdf
from iris.rag.citations import contains
from iris.rag.support import CellRef
from iris.rag.tables import cells, tables
from iris.runtime.cases import CASES, read_cases
from iris.schemas.media import ExtractMode
from tests.draw_chunking import CORPUS, all_files

LONG, COLUMNS, FIGURE = "listino-noleggio.pdf", "consegne-e-ritiri.pdf", "piattaforme-a-forbice.pdf"
PDFS = sorted((CORPUS / "documenti").glob("*.pdf"))
READ = {name: read["testo"] for name, read in json.loads((CORPUS / "letture.json").read_text(encoding="utf-8")).items()}
QUESTIONS = [json.loads(line) for line in (CORPUS / "domande.jsonl").read_text(encoding="utf-8").splitlines()]


def pages(name):
    """The number and the text of each page of a transcription."""
    parts = re.split(r"^\[pagina (\d+)\]\n\n", READ[name], flags=re.M)
    assert parts[0] == ""
    return list(zip(map(int, parts[1::2]), parts[2::2]))


def heading_lines(text):
    return [text[table.start : table.rows].split("\n")[0] for table in tables(text)]


def asked_of(name):
    return [CellRef(**one["cell"]) for one in QUESTIONS if one["cell"]["source_ref"] == name]


def test_three_documents_with_their_transcriptions():
    assert {path.name for path in PDFS} == set(READ) == {LONG, COLUMNS, FIGURE}


@pytest.mark.parametrize("path", PDFS, ids=lambda path: path.name)
def test_each_document_is_looked_at_and_read_whole(path):
    assert choose(media_ref(path)).mode is ExtractMode.VISUAL
    drawn = Pdf(path.read_bytes())
    read = pages(path.name)
    assert [number for number, _ in read] == list(range(1, drawn.count + 1))
    for (_, text), written in zip(read, drawn.texts([number for number, _ in read])):
        # without the figures and the marks of Markdown, which the text has too in its tables
        text, written = (re.sub(r"^\[.*\]$|^\|[-|]+\|$|^#+ |\|", " ", one, flags=re.M) for one in (text, written))
        assert Counter(text.split()) == Counter(written.split())


def test_the_long_table_goes_on_twice_and_loses_its_headings_once():
    first, second, third = (text for _, text in pages(LONG))
    assert heading_lines(first) == heading_lines(second) != []
    assert tables(third) == []
    rows = [line for line in READ[LONG].split("\n") if line.startswith("|") and "---" not in line and line not in heading_lines(first)]
    assert len(rows) >= 45 and len({cells(row)[0] for row in rows}) == len(rows)
    without = [cell for cell in asked_of(LONG) if any(contains(cell.row, line) for line in third.split("\n"))]
    assert len(without) >= 2


def test_questions_are_as_many_as_asked_of_each_document():
    assert [len(asked_of(name)) for name in (LONG, COLUMNS, FIGURE)] == [7, 3, 2]
    assert len({one["id"] for one in QUESTIONS}) == len({one["question"] for one in QUESTIONS}) == 12


@pytest.mark.parametrize("one", QUESTIONS, ids=lambda one: one["id"])
def test_each_question_has_one_cell(one):
    assert set(one) == {"id", "question", "answer", "cell", "accept"}
    cell = CellRef(**one["cell"])
    lines = READ[cell.source_ref].split("\n")
    [row] = [line for line in lines if contains(cell.row, line) and contains(cell.value, line)]
    with_column = {line for line in lines if contains(cell.column, line)}
    assert with_column == set(heading_lines(READ[cell.source_ref]))  # no other words can stand for the heading
    [headings] = with_column
    assert cells(row)[0] == cell.row
    assert cells(row)[cells(headings).index(cell.column)] == cell.value == one["answer"]
    assert re.search(r"\w", cell.value)
    assert any(all(contains(words, one["answer"]) for words in way) for way in one["accept"])


def test_the_corpus_is_apart_from_the_suite():
    cases = read_cases(CASES)
    assert len(cases) == 13
    asked = {text for file in cases for text in (file.case.input, *(earlier.input for earlier in file.content.before))}
    live = "\n".join(path.read_text(encoding="utf-8") for path in (Path(__file__).parent / "live").glob("*.py"))
    assert not [one["id"] for one in QUESTIONS if one["question"] in asked or one["question"] in live]


def test_the_corpus_is_the_one_the_script_draws():
    files = all_files()
    assert files == all_files()
    del files[f"documenti/{FIGURE}"]  # the bytes of a picture depend on pillow
    for name, data in files.items():
        assert (CORPUS / name).read_bytes() == data
