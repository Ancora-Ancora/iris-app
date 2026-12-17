import sys

import pytest

from iris.demo_strumenti import main
from tests.test_approval import FakeStdin, TtyErr

OFFERED = "request 1: tools offered: recall, search_web, save_note, set_reminder, send_message"


def run(capsys, argv):
    assert main(argv) == 0
    return capsys.readouterr().out


def test_default_denied(capsys):
    out = run(capsys, [])
    assert OFFERED in out
    assert "request 2: tools offered: none" in out
    assert "DENIED" in out
    assert "simulated answer: n" in out
    assert "messages sent: 0" in out


def test_approve(capsys):
    out = run(capsys, ["approva"])
    assert "send_message to Marta Rossi, telegram, @marta_rossi\n| " in out
    assert "simulated answer: y" in out
    assert "messages sent: 1" in out


def test_read_only_asks_nothing(capsys):
    out = run(capsys, ["lettura"])
    assert '"simulated": true' in out
    assert "Risotto" in out
    assert "Approve?" not in out
    assert "simulated answer" not in out
    assert "messages sent: 0" in out


def test_tool_error(capsys):
    out = run(capsys, ["errore"])
    assert "due_at: not an ISO 8601 date and time" in out


def test_placeholder(capsys):
    out = run(capsys, ["segnaposto"])
    assert "tool content: []" in out


def terminal(monkeypatch, typed):
    monkeypatch.setattr(sys, "stdin", FakeStdin(typed))
    monkeypatch.setattr(sys, "stderr", TtyErr())


def test_ask_yes(monkeypatch, capsys):
    terminal(monkeypatch, "s\n")
    out = run(capsys, ["chiedi"])
    assert "messages sent: 1" in out
    assert "simulated answer" not in out


def test_ask_empty_line(monkeypatch, capsys):
    terminal(monkeypatch, "\n")
    out = run(capsys, ["chiedi"])
    assert "messages sent: 0" in out


def test_unknown_argument():
    with pytest.raises(SystemExit) as stop:
        main(["boh"])
    assert stop.value.code == 2
