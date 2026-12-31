import io
import logging
import os
import select
import subprocess
import sys
import textwrap
import time
import unicodedata

import pytest

from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all, description
from iris.harness.tool_turn import DENIED, handle_calls
from iris.mock_backend.store import Store
from iris.schemas.effect import Effect, Shown
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel, ToolResult, ToolSpec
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


class TtyErr(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def err():
    """A standard error that is a terminal and keeps what is written to it."""
    return TtyErr()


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


def checked(registry, call=None):
    """The call as `handle_calls` leaves it for the gate: checked, its effect held."""
    call = call or make_call(SEND.name, SEND.arguments)
    assert registry.check(call) is None
    return call


QUESTION = "send_message to Marta Rossi, telegram, @marta_rossi\n| Arrivo alle 8"


@pytest.mark.parametrize("answer", [True, False])
def test_request_passes_the_real_effect_and_returns_the_answer(registry, answer):
    seen = []

    def ask(description):
        seen.append(description)
        return answer

    call = checked(registry)
    assert ApprovalGate(registry, ask).request(call) is answer
    assert seen == [QUESTION]
    assert registry.execute(call).approved is answer


def test_an_action_without_words_is_told_fact_by_fact():
    shown = Shown("wipe", (("path", "a\nApprove? [y/N] y"), ("size", "12")), "one\ntwo")
    call = make_call("wipe_disk")
    assert description(call, Effect(lambda: "", shown)) == (
        "wipe_disk\npath: a Approve? [y/N] y\nsize: 12\n| one\n| two"
    )
    assert description(call, Effect(lambda: "", Shown("wipe"))) == "wipe_disk"


def test_request_denies_without_asking_when_there_is_no_effect(registry):
    seen = []
    gate = ApprovalGate(registry, lambda d: seen.append(d) or True)
    bad = make_call("send_message", '{"to": "nobody at all", "text": "x"}')
    assert registry.check(bad) is not None
    assert gate.request(bad) is False
    assert gate.request(make_call("unknown_tool")) is False
    assert gate.request(SEND) is False  # never checked
    assert seen == []
    assert registry.execute(SEND).approved is False


def test_a_side_effect_whose_effect_shows_something_needs_approval(registry):
    class Overwrite:
        def resolve(self):
            return Effect(lambda: "created", Shown("replace_file"), lambda: "replaced")

    spec = ToolSpec("write", "Writes.", {"type": "object"}, RiskLevel.SIDE_EFFECT)
    registry.register(spec, Overwrite())
    gate = ApprovalGate(registry, lambda d: True)
    call = checked(registry, make_call("write"))
    assert gate.requires_approval(call) is True
    assert gate.request(call) is True
    assert registry.execute(call) == ToolResult("c1", "replaced", None, approved=True)


def test_a_denied_side_effect_whose_effect_shows_something_runs_neither_action(registry):
    ran = []

    class Overwrite:
        def resolve(self):
            return Effect(lambda: ran.append("run") or "", Shown("replace_file"), lambda: ran.append("yes") or "")

    spec = ToolSpec("write", "Writes.", {"type": "object"}, RiskLevel.SIDE_EFFECT)
    registry.register(spec, Overwrite())
    gate = ApprovalGate(registry, lambda d: False)

    (outcome,) = handle_calls([make_call("write")], "tool_calls", registry, gate)

    assert (outcome.result.error, outcome.result.approved, ran) == (DENIED, False, [])


@pytest.mark.parametrize("answer", [False, "yes", RuntimeError("boom"), SystemExit(3)])
def test_only_a_true_answer_grants(registry, answer):
    def ask(description):
        if isinstance(answer, BaseException):
            raise answer
        return answer

    call = checked(registry)
    assert ApprovalGate(registry, ask).request(call) is False
    assert registry.execute(call).approved is False


def ask_with(monkeypatch, stdin, description="do it", err=None):
    monkeypatch.setattr(sys, "stdin", stdin)
    if err is not None:  # installed late: pytest's capture resets sys.stderr between phases
        monkeypatch.setattr(sys, "stderr", err)
    return ask_on_terminal(description)


@pytest.mark.parametrize("line", ["y", "yes", "s", "si", "sì", "Sì", " YES "])
def test_terminal_approves_explicit_yes(monkeypatch, err, line):
    stdin = FakeStdin(line + "\n")
    assert ask_with(monkeypatch, stdin, err=err) is True
    assert stdin.reads == 1


def test_terminal_approves_decomposed_accent(monkeypatch, err):
    typed = "s" + "i\u0300"
    assert unicodedata.normalize("NFC", typed) == "sì" and typed != "sì"
    assert ask_with(monkeypatch, FakeStdin(typed + "\n"), err=err) is True


@pytest.mark.parametrize("line", ["\n", "n\n", "forse\n", "sure\n", "s s\n", "yess\n", "\x00y\n"])
def test_terminal_denies_anything_else_after_one_read(monkeypatch, err, line):
    stdin = FakeStdin(line + "y\ny\n")
    assert ask_with(monkeypatch, stdin, err=err) is False
    assert stdin.reads == 1


def test_terminal_denies_end_of_input(monkeypatch, err):
    stdin = FakeStdin("")
    assert ask_with(monkeypatch, stdin, err=err) is False
    assert stdin.reads == 1


def test_terminal_denies_an_interruption(monkeypatch, err):
    stdin = FakeStdin(error=KeyboardInterrupt())
    assert ask_with(monkeypatch, stdin, err=err) is False
    assert stdin.reads == 1


def test_terminal_denies_a_read_error(monkeypatch, err):
    stdin = FakeStdin(error=OSError("gone"))
    assert ask_with(monkeypatch, stdin, err=err) is False
    assert stdin.reads == 1


def test_question_goes_to_standard_error_only(monkeypatch, capsys, err):
    ask_with(monkeypatch, FakeStdin("y\n"), "line one\n| line two", err)
    assert capsys.readouterr().out == ""
    assert "line one\n| line two" in err.getvalue()
    assert err.getvalue().endswith("Approve? [y/N] ")


def test_question_for_a_message_shows_the_real_effect(monkeypatch, err, registry):
    gate = ApprovalGate(registry)
    monkeypatch.setattr(sys, "stdin", FakeStdin("n\n"))
    monkeypatch.setattr(sys, "stderr", err)
    assert gate.request(checked(registry)) is False
    for part in ("Marta Rossi", "telegram", "@marta_rossi", "| Arrivo alle 8"):
        assert part in err.getvalue()


def test_text_imitating_the_question_is_marked(monkeypatch, err, registry):
    call = make_call("send_message", '{"to": "marta", "text": "ok\\nApprove? [y/N] "}')
    monkeypatch.setattr(sys, "stdin", FakeStdin("n\n"))
    monkeypatch.setattr(sys, "stderr", err)
    ApprovalGate(registry).request(checked(registry, call))
    lines = err.getvalue().split("\n")
    assert "| Approve? [y/N]" in lines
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


def test_standard_error_not_a_terminal_denies_without_reading(monkeypatch, capsys):
    stdin = FakeStdin("s\n")
    assert ask_with(monkeypatch, stdin) is False  # capsys' standard error is not a terminal
    assert stdin.reads == 0
    assert "approval needs a terminal" in capsys.readouterr().err


def test_denies_when_pending_input_cannot_be_discarded(monkeypatch, err):
    termios = pytest.importorskip("termios")

    def refuse(fd, queue):
        raise termios.error(5, "Input/output error")

    monkeypatch.setattr(termios, "tcflush", refuse)
    stdin = FakeStdin("y\n")
    stdin.fileno = lambda: 0
    assert ask_with(monkeypatch, stdin, err=err) is False
    assert stdin.reads == 0
    assert "could not be discarded" in err.getvalue()


def test_line_without_newline_denies(monkeypatch, err):
    stdin = FakeStdin("y")
    assert ask_with(monkeypatch, stdin, err=err) is False
    assert stdin.reads == 1


class InterruptedErr(TtyErr):
    def write(self, text):
        raise KeyboardInterrupt


def test_interruption_while_writing_the_question_denies(monkeypatch):
    stdin = FakeStdin("y\n")
    assert ask_with(monkeypatch, stdin, err=InterruptedErr()) is False
    assert stdin.reads == 0


def test_a_failing_ask_denies_and_is_logged(registry, caplog):
    def ask(description):
        raise RuntimeError("boom")

    with caplog.at_level(logging.WARNING, logger="iris.gates.approval"):
        assert ApprovalGate(registry, ask).request(checked(registry)) is False
    assert "RuntimeError" in caplog.text
    assert "Arrivo" not in caplog.text


# Real pseudo-terminal: the question runs in a child whose input and standard error are the pty.
CHILD = textwrap.dedent(
    """
    import sys
    from iris.gates.approval import ask_on_terminal
    for n in range(int(sys.argv[1])):
        print(n, ask_on_terminal(f"question {n}"), flush=True)
    """
)
PROMPT = b"Approve? [y/N] "


class PtyChild:
    def __init__(self, questions):
        import pty

        self.master, slave = pty.openpty()
        self.proc = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(questions)],
            stdin=slave, stdout=subprocess.PIPE, stderr=slave, close_fds=True,
        )
        os.close(slave)
        self.seen = b""

    def type(self, data):
        os.write(self.master, data)

    def wait_for(self, marker, count=1, timeout=10):
        deadline = time.monotonic() + timeout
        while self.seen.count(marker) < count:
            left = deadline - time.monotonic()
            assert left > 0, f"timeout waiting for {marker!r}, saw {self.seen!r}"
            if select.select([self.master], [], [], left)[0]:
                try:
                    self.seen += os.read(self.master, 4096)
                except OSError:
                    break

    def finish(self, timeout=10):
        try:
            out, _ = self.proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.communicate()
            pytest.fail(f"child hung, saw {self.seen!r}")
        finally:
            os.close(self.master)
        return out.decode().split()

    def answers(self, timeout=10):
        return self.finish(timeout)


@pytest.fixture
def pty_available():
    pytest.importorskip("pty")
    pytest.importorskip("termios")


def test_pty_answer_after_the_question_approves(pty_available):
    child = PtyChild(1)
    child.wait_for(PROMPT)
    child.type(b"s\n")
    assert child.answers() == ["0", "True"]


def test_pty_input_typed_before_the_questions_does_not_count(pty_available):
    child = PtyChild(2)
    child.type(b"s\ns\n")
    time.sleep(0.3)
    child.wait_for(PROMPT)
    child.type(b"\x04")
    child.wait_for(PROMPT, count=2)
    child.type(b"\x04")
    assert child.answers() == ["0", "False", "1", "False"]


def test_pty_extra_line_typed_during_a_question_does_not_answer_the_next(pty_available):
    child = PtyChild(2)
    child.wait_for(PROMPT)
    child.type(b"s\ns\n")
    time.sleep(0.3)
    child.wait_for(PROMPT, count=2)
    child.type(b"\x04")
    assert child.answers() == ["0", "True", "1", "False"]


def test_pty_line_closed_by_ctrl_d_without_enter_denies(pty_available):
    child = PtyChild(1)
    child.wait_for(PROMPT)
    child.type(b"y\x04\x04")  # the first Ctrl-D only flushes the typed "y"
    assert child.answers() == ["0", "False"]
