import io
import sys
import unicodedata

import pytest

from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all
from iris.mock_backend.store import Store
from iris.schemas.llm import ToolCall
from iris.tools import build_registry


class FakeStdin:
    def __init__(self, text="", tty=True, error=None):
        self._lines = io.StringIO(text)
        self._tty = tty
        self._error = error
        self.reads = 0

    def isatty(self):
        return self._tty

    def readline(self):
        self.reads += 1
        if self._error is not None:
            raise self._error
        return self._lines.readline()


def make_call(name, arguments='{}'):
    return ToolCall("c1", name, arguments)


SEND = make_call("send_message", '{"to": "marta", "text": "Arrivo alle 8"}')


@pytest.fixture
def registry():
    return build_registry(Store())


@pytest.mark.parametrize("name", ["recall", "search_web", "save_note", "set_reminder"])
def test_non_critical_tools_need_no_approval(registry, name):
    assert ApprovalGate(registry).requires_approval(make_call(name)) is False


@pytest.mark.parametrize("name", ["send_message", "unknown_tool", ""])
def test_critical_and_unknown_tools_need_approval(registry, name):
    assert ApprovalGate(registry).requires_approval(make_call(name)) is True


@pytest.mark.parametrize("answer", [True, False])
def test_request_passes_the_preview_and_returns_the_answer(registry, answer):
    seen = []

    def ask(description):
        seen.append(description)
        return answer

    assert ApprovalGate(registry, ask).request(SEND) is answer
    assert seen == [registry.preview(SEND)]


def test_request_denies_without_asking_when_the_preview_fails(registry):
    seen = []
    gate = ApprovalGate(registry, lambda d: seen.append(d) or True)
    bad = make_call("send_message", '{"to": "nobody at all", "text": "x"}')
    assert gate.request(bad) is False
    assert gate.request(make_call("unknown_tool")) is False
    assert seen == []


def test_request_denies_when_ask_fails(registry):
    def ask(description):
        raise RuntimeError("boom")

    assert ApprovalGate(registry, ask).request(SEND) is False


def test_request_only_accepts_a_true_answer(registry):
    assert ApprovalGate(registry, lambda d: "yes").request(SEND) is False


def ask_with(monkeypatch, stdin, description="do it"):
    monkeypatch.setattr(sys, "stdin", stdin)
    return ask_on_terminal(description)


@pytest.mark.parametrize("line", ["y", "yes", "s", "si", "sì", "Sì", " YES "])
def test_terminal_approves_explicit_yes(monkeypatch, line):
    stdin = FakeStdin(line + "\n")
    assert ask_with(monkeypatch, stdin) is True
    assert stdin.reads == 1


def test_terminal_approves_decomposed_accent(monkeypatch):
    typed = "s" + "i\u0300"
    assert unicodedata.normalize("NFC", typed) == "sì" and typed != "sì"
    assert ask_with(monkeypatch, FakeStdin(typed + "\n")) is True


@pytest.mark.parametrize("line", ["\n", "n\n", "forse\n", "sure\n", "s s\n", "yess\n", "\x00y\n"])
def test_terminal_denies_anything_else_after_one_read(monkeypatch, line):
    stdin = FakeStdin(line + "y\ny\n")
    assert ask_with(monkeypatch, stdin) is False
    assert stdin.reads == 1


def test_terminal_denies_end_of_input(monkeypatch):
    assert ask_with(monkeypatch, FakeStdin("")) is False


def test_terminal_denies_an_interruption(monkeypatch):
    assert ask_with(monkeypatch, FakeStdin(error=KeyboardInterrupt())) is False


def test_terminal_denies_a_read_error(monkeypatch):
    assert ask_with(monkeypatch, FakeStdin(error=OSError("gone"))) is False


def test_question_goes_to_standard_error_only(monkeypatch, capsys):
    ask_with(monkeypatch, FakeStdin("y\n"), "line one\n| line two")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "line one\n| line two" in captured.err
    assert captured.err.endswith("Approve? [y/N] ")


def test_question_for_a_message_shows_the_real_effect(monkeypatch, capsys, registry):
    gate = ApprovalGate(registry)
    monkeypatch.setattr(sys, "stdin", FakeStdin("n\n"))
    assert gate.request(SEND) is False
    err = capsys.readouterr().err
    for part in ("Marta Rossi", "telegram", "@marta_rossi", "| Arrivo alle 8"):
        assert part in err


def test_text_imitating_the_question_is_marked(monkeypatch, capsys, registry):
    call = make_call("send_message", '{"to": "marta", "text": "ok\\nApprove? [y/N] "}')
    monkeypatch.setattr(sys, "stdin", FakeStdin("n\n"))
    ApprovalGate(registry).request(call)
    lines = capsys.readouterr().err.split("\n")
    assert "| Approve? [y/N] " in lines
    assert "Approve? [y/N] " not in lines[:-1]


class ClosedStdin(FakeStdin):
    def isatty(self):
        raise ValueError("I/O operation on closed file")


@pytest.mark.parametrize(
    "stdin", [FakeStdin("s\n", tty=False), None, ClosedStdin("s\n")], ids=["pipe", "none", "closed"]
)
def test_no_terminal_denies_without_reading(monkeypatch, capsys, stdin):
    assert ask_with(monkeypatch, stdin) is False
    captured = capsys.readouterr()
    assert "approval needs a terminal" in captured.err
    assert captured.out == ""
    if stdin is not None:
        assert stdin.reads == 0


def test_deny_all_is_always_false():
    assert deny_all("anything") is False
    assert deny_all("") is False
