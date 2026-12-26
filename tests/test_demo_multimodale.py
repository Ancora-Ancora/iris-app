"""The demo of the Readings: no key, no network."""

import re
import socket

import pytest

from iris import demo_multimodale
from tests.draw_fixtures import MEDIA


@pytest.fixture
def out(monkeypatch, capsys):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(socket.socket, "connect", lambda *given: pytest.fail("the network is used"))
    assert demo_multimodale.main([]) == 0
    return capsys.readouterr().out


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
