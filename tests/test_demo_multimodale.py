"""The demos of the multimodal step: no key, no network."""

import os
import re
import socket
import tempfile
from pathlib import Path

import pytest

from iris import demo_multimodale
from iris.tools import documents
from tests.draw_fixtures import MEDIA


@pytest.fixture
def run(monkeypatch, capsys):
    """The output of the demo with these arguments, without a key and without the network."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(socket.socket, "connect", lambda *given: pytest.fail("the network is used"))

    def run(*argv):
        assert demo_multimodale.main(list(argv)) == 0
        return capsys.readouterr().out

    return run


@pytest.fixture
def out(run):
    return run()


def test_both_readings_of_the_same_table(out):
    text, visual, choice = (out.index(mark) for mark in ("reading: text", "reading: visual", "=== the reading chosen"))
    assert text < visual < choice
    for reading in (out[text:visual], out[visual:choice]):
        assert "| Nord | 120 | 135 | 150 |" in reading
    assert "0 requests, 0 tokens" in out[text:visual]


def _blocks(out):
    """The lines of the choice under each value of the setting."""
    choice = out[out.index("=== the reading chosen") : out.index("=== a page is paid once")]
    _, visual, text = choice.strip().split("IRIS_RULED_TABLES=")
    assert visual.startswith("visual (the default)\n") and text.startswith("text\n")
    return [block.strip().splitlines()[1:] for block in (visual, text)]


def test_the_choice_for_each_file_with_its_cost(out):
    visual, text = _blocks(out)
    for line, (name, mode, rule) in zip(
        visual,
        (
            ("appunti.png", "visual", "it is an image"),
            ("tabella.pdf", "visual", "page 1 has a table"),
            ("lineare.pdf", "text", "only running text"),
            ("scansione.pdf", "visual", "page 1 is an image without text"),
            ("figura.pdf", "visual", "images fill over a fifth of page 1"),
            ("senza-bordi.pdf", "visual", "page 1 has text in columns"),
        ),
        strict=True,
    ):
        assert re.fullmatch(rf"{re.escape(name)}: {mode}, {rule}; \d+ requests?, \d+ tokens", line)
    # Only the ruled table is read otherwise, and the other files are paid again: no block takes the pages of the other.
    ((before, after),) = [(a, b) for a, b in zip(visual, text, strict=True) if a != b]
    assert before.startswith("tabella.pdf: ")
    assert after == "tabella.pdf: text, page 1 has a table with borders, rebuilt from its text; 0 requests, 0 tokens"
    assert "again: 0 requests, 0 tokens, all kept" in out


def test_the_setting_of_who_runs_it_is_not_followed(run, monkeypatch):
    monkeypatch.delenv("IRIS_RULED_TABLES", raising=False)
    unset = run()
    monkeypatch.setenv("IRIS_RULED_TABLES", "text")
    assert run() == unset


def test_its_files_are_those_of_the_tests():
    files = sorted(demo_multimodale.FILES.iterdir())
    assert len(files) == 6
    assert all(file.read_bytes() == (MEDIA / file.name).read_bytes() for file in files)


def test_five_paths(run, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    out = run("cartella")
    lines = dict(re.findall(r"^(\S+): (allowed|refused, .+)$", out, re.M))
    assert len(lines) == 5
    assert [path for path, verdict in lines.items() if verdict == "allowed"] == ["riepilogo.pdf"]
    refused = set(lines) - {"riepilogo.pdf"}
    assert {"../fuori.pdf", "/etc/passwd", "appunti.pdf"} < refused
    (other,) = refused - {"../fuori.pdf", "/etc/passwd", "appunti.pdf"}
    assert other.startswith("../../anna/lavoro/")
    assert "appunti.pdf is a link" in out
    assert str(tmp_path) not in out


def test_two_documents_and_a_refusal(run, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    out = run("documenti")
    pdf = out.index("riepilogo.pdf\n")
    docx = out.index("riepilogo.docx\n")
    question = out.index("question:\n")
    no = out.index("simulated answer: no")
    refusal = out.index("error: DENIED")
    assert pdf < docx < question < no < refusal
    asked, kept = out[question:no], out[refusal:]
    assert "crea_documento replaces riepilogo.pdf (" in asked and "300 €" in asked
    assert "riepilogo.pdf is as it was, byte for byte" in kept
    for text in (out[pdf:docx], out[docx:question], kept):
        assert "Riepilogo di marzo" in text and "perché" in text and "€" in text and "Toner" in text
        assert "300" not in text
    # The question says where the file is; nothing else names a folder of this computer.
    assert out.count(str(tmp_path)) == asked.count(str(tmp_path)) == 1


@pytest.mark.parametrize("failing", ["pdf", "docx"])
def test_a_document_that_fails_is_told_without_a_word_on_a_file_it_never_touched(run, tmp_path, monkeypatch, failing):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    drawn = documents.typeset

    def typeset(markdown, formato, title):
        if formato == failing and "300" not in markdown:
            raise documents.NotDrawable("it cannot be drawn")
        return drawn(markdown, formato, title)

    monkeypatch.setattr(documents, "typeset", typeset)
    out = run("documenti")
    first = out[out.index("=== crea_documento") : out.index("question:\n") if "question:\n" in out else None]
    assert "error: it cannot be drawn" in first and "as it was" not in first


def test_four_citations_of_one_cell_and_one_supports_it(run):
    out = run("citazioni")
    cases = out.split("\n\n")[1:]
    assert [case.splitlines()[0] for case in cases] == [
        "the row of the value, quoted whole",
        "the row of another mode",
        "the value alone",
        "the same row in another document",
    ]
    assert [case.strip().splitlines()[-1].strip() for case in cases] == [
        "supports the value",
        "does not support it: the value is missing",
        "does not support it: the heading of the row is not on the line of the value",
        "does not support it: it is of another document",
    ]
    assert "| Modalità | VB-10 | VB-10 X |" in cases[0]
    assert "| Modalità | VB-10 | VB-10 X |" in cases[2] and "Tour" not in cases[2]  # the columns, not the row


def test_without_an_argument_it_does_what_it_did(out):
    assert "reading: text" in out and "a page is paid once" in out
    assert "allowed" not in out and "riepilogo" not in out


def test_the_files_of_the_owner_are_not_touched(run, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    run("cartella")
    run("documenti")
    assert not Path(os.environ["IRIS_FILES"]).exists()
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_argument(capsys):
    with pytest.raises(SystemExit) as stopped:
        demo_multimodale.main(["altro"])
    assert stopped.value.code == 2
