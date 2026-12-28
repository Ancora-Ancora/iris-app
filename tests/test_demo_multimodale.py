"""The demos of the multimodal step: no key, no network."""

import os
import re
import socket
import tempfile
from pathlib import Path

import pytest

from iris import demo_multimodale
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
    text, visual = out.index("reading: text"), out.index("reading: visual")
    assert text < visual
    assert "| Nord | 120 | 135 | 150 |" in out[visual:] and "| Nord |" not in out[text:visual]
    assert "0 requests, 0 tokens" in out[text:visual]


def test_the_choice_for_each_file_with_its_cost(out):
    for name, mode, rule in (
        ("appunti.png", "visual", "it is an image"),
        ("tabella.pdf", "visual", "page 1 has a table"),
        ("lineare.pdf", "text", "only running text"),
        ("scansione.pdf", "visual", "page 1 is an image without text"),
        ("figura.pdf", "visual", "images fill over a fifth of page 1"),
        ("senza-bordi.pdf", "visual", "page 1 has text in columns"),
    ):
        (line,) = re.findall(rf"^{re.escape(name)}: {mode}, {rule}; .*$", out, re.M)
        assert re.search(r"\d+ requests?, \d+ tokens", line)
    assert "again: 0 requests, 0 tokens, all kept" in out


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
    refusal = out.index('error: the name is already there, and nothing is replaced: choose another one, not "riepilogo.pdf"')
    assert pdf < docx < refusal
    for text in (out[pdf:docx], out[docx:refusal]):
        assert "Riepilogo di marzo" in text and "perché" in text and "€" in text and "Toner" in text
    assert str(tmp_path) not in out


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
