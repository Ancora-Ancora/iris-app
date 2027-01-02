import io
import os
import re
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import iris.chat
from iris.chat import main
from iris.config import PROJECT_ROOT, ConfigError, load_settings
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.sample import EXCHANGES, SYSTEM, SampleProvider, simulated_summary
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.workspace.workspace import Workspace
from tests.modes import own_folders, write_mode

NOTE = ("save_note", {"content": "Buy milk"})
MESSAGE = ("send_message", {"to": "marta", "text": "Arrivo alle 8"})
SEARCH = ("search_web", {"query": "python"})
HINT = "[the context is full: write a shorter message or open a new chat]"


class ChatProvider(LLMProvider):
    """One step per request with Tools; a step may be any exception, KeyboardInterrupt included."""

    def __init__(self, *steps, summary=None):
        self._script = ScriptedProvider([s if not isinstance(s, BaseException) else answer("") for s in steps])
        self._steps = steps
        self._summary = summary or answer("short")
        self.summary_requests = []

    @property
    def requests(self):
        return [messages for messages, _ in self._script.requests]

    def complete(self, messages, tools=None):
        if tools is None:
            self.summary_requests.append(messages)
            return self._outcome(self._summary)
        response = self._script.complete(messages, tools)
        step = self._steps[min(len(self._script.requests), len(self._steps)) - 1]
        return self._outcome(step) if isinstance(step, BaseException) else response

    @staticmethod
    def _outcome(step):
        if isinstance(step, BaseException):
            raise step
        return step


class Terminal:
    """Standard input at a terminal: each item is a line, or an exception to raise; then the end."""

    def __init__(self, *items):
        self._items = list(items)

    def isatty(self):
        return True

    def fileno(self):
        raise io.UnsupportedOperation("fileno")

    def readline(self):
        item = self._items.pop(0) if self._items else ""
        if isinstance(item, BaseException):
            raise item
        return item


class TtyOut(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(autouse=True)
def fixed(tmp_path, monkeypatch, fake_provider):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def script(monkeypatch):
    def install(*steps, summary=None):
        provider = ChatProvider(*steps, summary=summary)
        monkeypatch.setattr(iris.chat, "create_provider", lambda settings: provider)
        return provider

    return install


@pytest.fixture
def pipe(monkeypatch):
    def install(data):
        raw = data if isinstance(data, bytes) else data.encode()
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))

    return install


def texts(messages):
    return [m["content"] for m in messages]


def request_of(messages):
    """What the person wrote in the request in progress, without its date."""
    last = [m["content"] for m in messages if m["role"] == "user"][-1]
    return last.split("\n\n", 1)[1]


# Chat with IRIS


def test_second_request_builds_on_the_first(script, pipe, capsys):
    provider = script(answer("Noted."), answer("It is 4817."))
    pipe("The code is 4817\nWhat is the code?\n")
    assert main([]) == 0
    first, reply, second = provider.requests[1][1:]
    assert first["role"] == "user" and first["content"].endswith("\n\nThe code is 4817")
    assert reply == {"role": "assistant", "content": "Noted."}
    assert second["content"].endswith("\n\nWhat is the code?")


def test_standard_output_holds_exactly_the_answers(script, pipe, capsys):
    script(calls(NOTE), answer("Saved."), answer("Two\nlines."), answer("x"))
    pipe("Save\n\n   \n/context\n/aiuto\n!Go on\n/exit\nnever read\n")
    assert main(["--verbose"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Saved.\nTwo\nlines.\n"
    assert "turn 1: save_note done" in captured.err
    assert "stop:" not in captured.err


def test_chat_goes_on_after_an_error(script, pipe, capsys):
    script(ProviderError("down"), answer("Here I am."))
    pipe("One\nTwo\n")
    assert main([]) == 0
    captured = capsys.readouterr()
    assert captured.err.count("stop: error (down)") == 1
    assert captured.err.count("stop:") == 1
    assert captured.out.endswith("Here I am.\n")


def test_piped_input_denies_a_critical_call_and_keeps_the_next_line(script, pipe, monkeypatch, capsys):
    # The next line is a yes, and standard error is a terminal: it still may not answer the question.
    provider = script(calls(MESSAGE), answer("Yes to what?"))
    monkeypatch.setattr(sys, "stderr", TtyOut())
    pipe("Tell Marta\ny\n")
    assert main([]) == 0
    err = sys.stderr.getvalue()
    assert [request_of(m) for m in provider.requests] == ["Tell Marta", "y"]
    assert "turn 1: send_message denied" in err and "stop: denied" in err
    assert "Approve?" not in err and "you>" not in err
    assert "[no effects]" in err
    assert "you>" not in capsys.readouterr().out


def test_blank_lines_and_a_lone_mark_are_ignored(script, pipe, capsys):
    provider = script(answer("x"))
    pipe("\n  \t \n\u200b\n!\n!  \n! \u200b\n")
    assert main([]) == 0
    captured = capsys.readouterr()
    assert provider.requests == []
    assert captured.out == "" and captured.err.splitlines() == ["[no effects]"]


def test_pipe_with_invalid_bytes_crlf_and_no_last_newline(script, pipe, capsys):
    provider = script(answer("ok"))
    pipe(b"caff\xe8 nero\r\n  last one")
    assert main([]) == 0
    assert [request_of(m) for m in provider.requests] == ["caff\ufffd nero", "last one"]


def test_unpaired_surrogates_are_replaced(script, monkeypatch):
    provider = script(answer("ok"))
    monkeypatch.setattr(sys, "stdin", Terminal("a\udce8b\n"))
    assert main([]) == 0
    assert request_of(provider.requests[0]) == "a\ufffdb"


def test_closed_standard_input_is_the_end(script, monkeypatch, capsys):
    script(answer("x"))
    monkeypatch.setattr(sys, "stdin", None)
    assert main([]) == 0
    assert capsys.readouterr().err == "[no effects]\n"


def test_prompt_at_a_terminal(script, monkeypatch, capsys):
    script(answer("Hello."))
    out = TtyOut()
    monkeypatch.setattr(sys, "stdin", Terminal("Hi\n"))
    monkeypatch.setattr(sys, "stdout", out)
    assert main([]) == 0
    assert out.getvalue() == "you> Hello.\nyou> "
    assert "you>" not in capsys.readouterr().err


def test_prompt_goes_to_standard_error_when_the_output_is_not_a_terminal(script, monkeypatch, capsys):
    script(answer("Hello."))
    monkeypatch.setattr(sys, "stdin", Terminal("Hi\n"))
    assert main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Hello.\n"
    assert captured.err.count("you> ") == 2


def test_each_request_has_the_date_of_its_own_run(script, pipe, monkeypatch):
    provider = script(answer("ok"))
    start = datetime(2026, 12, 18, 8, 30, tzinfo=timezone(timedelta(hours=1)))
    clock = FakeClock(start, timedelta(minutes=9))
    monkeypatch.setattr(iris.chat, "TurnController", lambda *limits: TurnController(*limits, clock=clock))
    pipe("One\nTwo\n")
    assert main([]) == 0
    first, _, second = texts(provider.requests[1])[1:]
    assert "2026-12-18T08:30:00+01:00" in first
    date = re.search(r"2026-12-18T\d\d:\d\d:\d\d", second).group()
    assert date > "2026-12-18T08:30:00"


def test_each_run_has_its_own_limits(script, pipe, capsys):
    script(calls(SEARCH), answer("One."), calls(SEARCH), answer("Two."))
    pipe("One\nTwo\n")
    assert main(["--max-turns", "2"]) == 0
    assert capsys.readouterr().out == "One.\nTwo.\n"


def test_answer_and_error_lines_hold_no_control_character(script, pipe, capsys):
    script(answer("a\x1b[2Jb"), ProviderError("bad\x1b[2J"))
    pipe("One\nTwo\n")
    main([])
    captured = capsys.readouterr()
    assert captured.out.startswith("a [2Jb\n")
    assert "\x1b" not in captured.out + captured.err


# Marks and commands


def test_protected_message_survives_a_compaction(script, pipe, capsys, monkeypatch):
    monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "0")
    provider = script(answer("Va bene. " * 60))
    pipe("!Rispondi sempre con una frase.\n" + "Altro testo qui\n" * 3)
    assert main(["--verbose"]) == 0
    sent = texts(provider.requests[0])[-1]
    assert sent.endswith("\n\nRispondi sempre con una frase.")
    last = texts(provider.requests[-1])
    assert any(t.startswith("[summary of the earlier conversation") for t in last)
    assert last.count(sent) == 1
    err = capsys.readouterr().err
    assert err.splitlines().count("[protected]") == 1


def test_protected_text_may_look_like_a_command(script, pipe):
    provider = script(answer("ok"))
    pipe("! /exit\n")
    main([])
    assert request_of(provider.requests[0]) == "/exit"


def test_measures_on_request(script, pipe, capsys):
    provider = script(answer("ok"))
    pipe("One\nTwo\n/context\n")
    assert main([]) == 0
    assert len(provider.requests) == 2
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[context")]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[context: 2 requests, peak about \d+ tokens, total about \d+; "
        r"0 compactions, 0 restarts, summaries 0\+0 tokens\]",
        lines[0],
    )


@pytest.mark.parametrize(
    "line, shown", [("/aiuto", "/aiuto"), ("/", "/"), ("/Exit", "/Exit"), ("/a\x1b[2J\u202eb", "/a [2J b")]
)
def test_unknown_command(script, pipe, capsys, line, shown):
    provider = script(answer("x"))
    pipe(f"{line}\n")
    assert main([]) == 0
    err = capsys.readouterr().err
    assert err.splitlines()[0] == f"unknown command {shown}: use /attach file, /context, /memory, /save name, /saved or /exit"
    assert provider.requests == []


@pytest.mark.parametrize("line", ["/etc/hosts what is it?", "/etc/hosts", "/exit now"])
def test_a_line_that_only_starts_like_a_command_is_sent(script, pipe, line):
    provider = script(answer("x"))
    pipe(f"{line}\n")
    main([])
    assert request_of(provider.requests[0]) == line


# Created documents


def test_a_document_is_said_at_once_and_at_the_end(script, pipe, monkeypatch):
    pdf = ("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": "riepilogo"})
    script(calls(pdf), answer("È in riepilogo.pdf."))
    said = io.StringIO()  # both streams, to see the order
    monkeypatch.setattr(sys, "stdout", said)
    monkeypatch.setattr(sys, "stderr", said)
    pipe("Prepara il riepilogo\n")
    assert main([]) == 0
    path = Workspace.for_user("local").folder / "riepilogo.pdf"
    lines = said.getvalue().splitlines()
    assert lines.index(f"[file created: {path}]") < lines.index("È in riepilogo.pdf.")
    assert lines[-2:] == ["[files of the workspace, real files on this computer]", f"  {path}: created"]
    assert "[no effects]" not in lines


@pytest.mark.parametrize("name", ["riepilogo  di  marzo.pdf", "spesa\u00a0marzo.pdf", "famiglia 👩\u200d💻.pdf"])
def test_the_path_said_is_the_one_of_the_document(script, pipe, capsys, name):
    script(calls(("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": name})), answer("Fatto."))
    pipe("Prepara il riepilogo\n")
    assert main([]) == 0
    [said] = re.findall(r"^\[file created: (.*)\]$", capsys.readouterr().err, re.MULTILINE)
    assert Path(said).name == name and Path(said).is_file()


def test_the_path_said_does_not_harm_the_terminal(script, pipe, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / "a\x1b[2J\nb"))
    script(calls(("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": "x"})), answer("Fatto."))
    pipe("Prepara il riepilogo\n")
    assert main([]) == 0
    assert f"[file created: {tmp_path}/a [2J b/local/lavoro/x.pdf]" in capsys.readouterr().err.splitlines()


def test_each_thing_done_to_a_file_is_said_at_once_and_listed_once(script, pipe, capsys):
    script(
        calls(("write_file", {"path": "a.md", "content": "uno due\n"})),
        calls(("edit_file", {"path": "a.md", "old": "uno", "new": "1"})),
        answer("Fatto."),
    )
    pipe("Scrivi\n")

    assert main([]) == 0

    lines = capsys.readouterr().err.splitlines()
    path = Workspace.for_user("local").folder / "a.md"
    assert lines.index(f"[file created: {path}]") < lines.index(f"[file changed: {path}]")
    assert lines[-1] == f"  {path}: created and changed"


# End of the chat


def test_effects_at_the_end(script, pipe, capsys):
    script(calls(NOTE), answer("Saved."), answer("ok"))
    pipe("Save\nTwo\nThree\n/exit\n")
    assert main([]) == 0
    err = capsys.readouterr().err
    assert err.count("[effects, simulated and kept on this computer]") == 1
    assert re.search(r"^  note .*Buy milk$", err, re.M)


def test_interrupted_while_working(script, pipe, capsys):
    script(calls(NOTE), KeyboardInterrupt())
    pipe("Save\nnever sent\n")
    assert main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "Traceback" not in captured.err
    assert "Buy milk" in captured.err


def test_interrupted_during_a_summary(script, pipe, capsys, monkeypatch):
    monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "0")
    provider = script(calls(NOTE), answer("Saved."), summary=KeyboardInterrupt())
    pipe("Save\nTwo\n")
    assert main([]) == 0
    assert provider.summary_requests
    assert "Buy milk" in capsys.readouterr().err


def test_interrupted_at_the_prompt(script, monkeypatch, capsys):
    script(calls(NOTE), answer("Saved."))
    monkeypatch.setattr(sys, "stdin", Terminal("Save\n", KeyboardInterrupt()))
    assert main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Saved.\n" and "Buy milk" in captured.err


def test_interrupted_at_start(monkeypatch, capsys):
    def interrupted(settings):
        raise KeyboardInterrupt

    monkeypatch.setattr(iris.chat, "create_provider", interrupted)
    assert main([]) == 0
    assert capsys.readouterr().err.splitlines()[-1] == "[no effects]"


def test_interrupted_at_the_approval_question(script, monkeypatch):
    provider = script(calls(MESSAGE), answer("Still here."))
    err = TtyOut()
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "stdin", Terminal("Tell Marta\n", KeyboardInterrupt(), "Two\n"))
    assert main([]) == 0
    assert err.getvalue().count("Approve?") == 1
    assert "turn 1: send_message denied" in err.getvalue() and "[no effects]" in err.getvalue()
    assert [request_of(m) for m in provider.requests] == ["Tell Marta", "Two"]


def test_configuration_error_at_the_first_request(script, pipe, capsys):
    script(calls(NOTE), answer("Saved."), ConfigError("no\nsign-in"))
    pipe("Save\nTwo\nThree\n")
    assert main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == "Saved.\n"
    assert captured.err.splitlines().count("iris: no sign-in") == 1
    assert "Buy milk" in captured.err


@pytest.mark.parametrize("args", [["--identity", "missing.md"], ["--budget", "0"], ["--max-turns", "x"]])
def test_start_up_error(script, pipe, capsys, args):
    provider = script(answer("x"))
    pipe("One\n")
    assert main(args) == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ") and len(err.splitlines()) == 1
    assert provider.requests == []


@pytest.fixture
def second_interruption(monkeypatch):
    """A Ctrl-C that arrives when the chat is about to print the effects."""
    real = iris.chat.print_kept_effects

    def interrupted(kept, before, documents):
        signal.raise_signal(signal.SIGINT)
        real(kept, before, documents)

    monkeypatch.setattr(iris.chat, "print_kept_effects", interrupted)


@pytest.mark.parametrize("end", ["/exit\n", "", KeyboardInterrupt()])
def test_second_interruption_does_not_cut_the_effects(script, monkeypatch, capsys, second_interruption, end):
    script(calls(NOTE), answer("Saved."))
    monkeypatch.setattr(sys, "stdin", Terminal("Save\n", end))
    before = signal.getsignal(signal.SIGINT)
    assert main([]) == 0
    assert "Buy milk" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGINT) is before


def test_second_interruption_at_start(monkeypatch, capsys, second_interruption):
    def interrupted(settings):
        raise KeyboardInterrupt

    monkeypatch.setattr(iris.chat, "create_provider", interrupted)
    before = signal.getsignal(signal.SIGINT)
    assert main([]) == 0
    assert capsys.readouterr().err == "[no effects]\n"
    assert signal.getsignal(signal.SIGINT) is before


def test_runs_outside_the_main_thread(script, pipe, capsys):
    script(answer("ok"))
    pipe("One\n")
    codes = []
    thread = threading.Thread(target=lambda: codes.append(main([])))
    thread.start()
    thread.join(10)
    assert codes == [0] and capsys.readouterr().out == "ok\n"


# Output that cannot be printed


def test_characters_the_output_cannot_hold_are_replaced(script, pipe, monkeypatch):
    script(answer("caff\u00e8 \u20ac"), answer("ok"))
    pipe("One\nTwo\n")
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    assert main([]) == 0
    assert raw.getvalue().split() == [b"caff?", b"?", b"ok"]


@pytest.mark.parametrize("terminal", [True, False])
def test_no_standard_output_is_the_end(script, pipe, monkeypatch, capsys, terminal):
    provider = script(answer("x"))
    pipe("One\n")
    if terminal:
        monkeypatch.setattr(sys, "stdin", Terminal("One\n"))
    monkeypatch.setattr(sys, "stdout", None)
    assert main([]) == 0
    assert provider.requests == []
    assert capsys.readouterr().err == "[no effects]\n"


PIPED_CHILD = textwrap.dedent(
    """
    import sys
    import iris.chat
    from iris.harness.scripted import ScriptedProvider, answer, calls
    note = calls(("save_note", {"content": "Buy milk"}))
    provider = ScriptedProvider([note, answer("Saved."), answer("Nobody reads this.")])
    iris.chat.create_provider = lambda settings: provider
    sys.exit(iris.chat.main([]))
    """
)


def test_closed_output_ends_the_chat_with_the_effects():
    child = subprocess.Popen(
        [sys.executable, "-c", PIPED_CHILD], text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        child.stdin.write("Save\n")
        child.stdin.flush()
        assert child.stdout.readline() == "Saved.\n"
        child.stdout.close()  # what `| head -1` does
        child.stdin.write("Two\nThree\n")
        child.stdin.close()
        err = child.stderr.read()
        assert child.wait(timeout=15) == 0, err
    finally:
        child.kill()
        child.wait()
        child.stderr.close()
    assert "Buy milk" in err
    assert err.count(": answer") == 2  # the third message is not pursued
    assert "Traceback" not in err and "BrokenPipe" not in err


# Options


def test_no_option_approves(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    options = set(re.findall(r"--[a-z-]+", capsys.readouterr().out))
    assert options == {
        "--help", "--mode", "--model", "--identity", "--nega", "--verbose", "--resume",
        "--max-turns", "--max-seconds", "--max-tokens", "--budget",
    }


def test_deny_without_asking(script, monkeypatch):
    script(calls(MESSAGE), answer("ok"))
    err = TtyOut()
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "stdin", Terminal("Tell Marta\n", "y\n"))
    assert main(["--nega"]) == 0
    assert "Approve?" not in err.getvalue() and "send_message denied" in err.getvalue()


def test_tight_budget(pipe, capsys, monkeypatch, tmp_path):
    sample = SampleProvider()

    class Provider(LLMProvider):
        def complete(self, messages, tools=None):
            return simulated_summary(messages) if tools is None else sample.complete(messages, tools)

    monkeypatch.setattr(iris.chat, "create_provider", lambda settings: Provider())
    monkeypatch.setenv("IRIS_CONTEXT_MAX_TOKENS", "90000")
    monkeypatch.setenv("IRIS_MAX_TOOL_RESULT_TOKENS", "2500")  # for the warning: the budget holds the Tools
    (tmp_path / "identity.md").write_text(SYSTEM)
    pipe("".join(("!" if e.protected else "") + e.request + "\n" for e in EXCHANGES))
    assert main(["--identity", "identity.md", "--budget", "4800", "--verbose"]) == 0
    err = capsys.readouterr().err
    sizes = [int(n) for n in re.findall(r"^\[context \d+: about (\d+) tokens", err, re.M)]
    assert len(sizes) == len(sample.requests) == len(EXCHANGES)
    assert max(sizes) <= 4800
    assert "[compaction: " in err
    assert "IRIS_MAX_TOOL_RESULT_TOKENS (2500) is above half of IRIS_CONTEXT_MAX_TOKENS (4800)" in err


def test_measures_after_every_answer_with_verbose(script, pipe, capsys):
    script(answer("ok"))
    pipe("One\nTwo\n")
    main(["--verbose"])
    err = capsys.readouterr().err
    assert err.startswith("[provider=")
    assert re.findall(r"^\[context: (\d+) requests", err, re.M) == ["1", "2"]
    pipe("One\nTwo\n")
    main([])
    assert "[context" not in capsys.readouterr().err


# Budget and warnings


def test_too_much_protected_content(script, pipe, capsys, monkeypatch):
    monkeypatch.setenv("IRIS_MAX_TOOL_RESULT_TOKENS", "500")
    provider = script(answer("ok"))
    pipe("!" + "keep this " * 250 + "\n" + "!" + "and this " * 250 + "\nTwo\n")
    assert main(["--budget", "6280"]) == 0
    captured = capsys.readouterr()
    assert len(provider.requests) == 1
    assert captured.out.count("the context does not fit its budget") == 2
    lines = captured.err.splitlines()
    assert lines.count(HINT) == 2
    assert lines[lines.index(HINT) - 1].startswith("stop: error (context budget of 6280 tokens")


def test_no_hint_for_another_error(script, pipe, capsys):
    script(ProviderError("down"))
    pipe("One\n")
    main([])
    assert HINT not in capsys.readouterr().err


def test_restart_is_shown_without_options_and_the_chat_goes_on(script, pipe, capsys, monkeypatch):
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "1")
    script(answer("word " * 400))
    pipe("One\nTwo\nThree\nFour\nFive\nSix\n")
    assert main(["--budget", "5590"]) == 0
    err = capsys.readouterr().err
    assert re.search(r"^\[restart: .* only in the archive \(arc-\d+\)\]$", err, re.M)
    assert "stop:" not in err and "compaction" not in err and "[context" not in err


def test_failed_summary_is_shown_without_options(script, pipe, capsys, monkeypatch):
    monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "0")
    script(answer("ok"), summary=ProviderError("down"))
    pipe("One\nTwo\n")
    assert main([]) == 0
    captured = capsys.readouterr()
    assert captured.err.count("[the conversation was not summarised: ") == 1
    assert captured.out == "ok\nok\n"


# Real pseudo-terminal: the child's input, output and error are its controlling terminal.

CHILD = textwrap.dedent(
    """
    import fcntl, sys, termios
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    import iris.chat
    from iris.harness.scripted import ScriptedProvider, answer, calls
    message = calls(("send_message", {"to": "marta", "text": "Arrivo alle 8"}))
    provider = ScriptedProvider([message, answer("DENIED-ONE"), message, answer("SENT-TWO")])
    iris.chat.create_provider = lambda settings: provider
    sys.exit(iris.chat.main([]))
    """
)


def test_pty_interruption_denies_at_the_question_and_ends_at_the_prompt():
    pty = pytest.importorskip("pty")
    master, slave = pty.openpty()
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD], stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
    )
    os.close(slave)
    seen = b""

    def wait_for(marker, count=1):
        nonlocal seen
        deadline = time.monotonic() + 15
        while seen.count(marker) < count:
            assert select.select([master], [], [], max(0, deadline - time.monotonic()))[0], seen
            try:
                seen += os.read(master, 4096)
            except OSError:  # the child closed the terminal
                break
        assert seen.count(marker) >= count, seen

    try:
        wait_for(b"you> ")
        os.write(master, b"Tell Marta\n")
        wait_for(b"Approve? [y/N] ")
        time.sleep(0.3)  # until it reads: an interruption just before would wait for a line
        os.write(master, b"\x03")
        wait_for(b"DENIED-ONE")
        wait_for(b"you> ", 2)
        os.write(master, b"Again\ny\n")  # the yes pasted with the message does not answer the question
        wait_for(b"Approve? [y/N] ", 2)
        os.write(master, b"s\n")
        wait_for(b"SENT-TWO")
        wait_for(b"you> ", 3)
        time.sleep(0.3)
        os.write(master, b"\x03")
        wait_for(b"  message ")
        assert child.wait(timeout=15) == 0
    finally:
        child.kill()
        child.wait()
        os.close(master)
    assert b"Traceback" not in seen and seen.count(b"  message ") == 1


# Files attached

MEDIA = PROJECT_ROOT / "tests" / "fixtures" / "media"


def images_of(messages):
    return [p for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]


def test_a_file_goes_with_the_next_request_only(script, pipe, capsys):
    provider = script(answer("Vedo."), answer("Sì."))
    pipe(f"/attach {MEDIA / 'appunti.png'}\n\n/context\nCosa vedi?\nE poi?\n")
    assert main([]) == 0
    assert "[attached: appunti.png]" in capsys.readouterr().err.splitlines()
    first, second = provider.requests
    assert len(images_of(first)) == len(images_of(second)) == 1
    assert isinstance(second[-1]["content"], str)


def test_a_file_that_cannot_be_attached_is_told_and_the_chat_goes_on(script, pipe, capsys, tmp_path):
    (tmp_path / "a.txt").write_text("ciao")
    provider = script(answer("Ok."))
    pipe("/attach manca.png\n/attach a.txt\n/attach\nCiao\n")
    assert main([]) == 0
    seen = capsys.readouterr()
    assert seen.out == "Ok.\n" and images_of(provider.requests[0]) == []
    lines = [line for line in seen.err.splitlines() if line.startswith("iris: not attached: ")]
    assert ["manca.png" in lines[0], "a.txt" in lines[1], "/attach" in lines[2]] == [True] * 3


def test_a_request_takes_four_files(script, pipe, capsys, tmp_path):
    from PIL import Image

    for n in range(5):
        Image.new("RGB", (40 + n, 40)).save(tmp_path / f"foto {n}.png")
    provider = script(answer("Ok."))
    pipe("".join(f"/attach {name}\n" for name in ["foto 0.png", "foto 0.png", "'foto 1.png'", *(f"foto {n}.png" for n in (2, 3, 4))]) + "Ciao\n")
    assert main([]) == 0
    err = capsys.readouterr().err
    assert err.count("[attached: ") == 5 and "at most 4 files" in err
    assert len(images_of(provider.requests[0])) == 4
    assert [p.name for p in load_settings().files_path.rglob("foto 4*")] == []


def test_a_saved_conversation_with_an_image_is_taken_up(script, pipe, capsys):
    script(answer("Vedo."))
    pipe(f"/attach {MEDIA / 'appunti.png'}\nCosa vedi?\n/save foto\n")
    assert main([]) == 0
    provider = script(answer("Ancora."))
    pipe("E ora?\n")
    assert main(["--resume", "foto"]) == 0
    assert len(images_of(provider.requests[0])) == 1


# The Mode of the chat


def test_a_tool_the_mode_does_not_list_is_not_offered_in_the_chat(script, pipe, tmp_path, monkeypatch, capsys):
    modes, _ = own_folders(monkeypatch, tmp_path)
    write_mode(modes, "quiet", identity="SOUL.md", tools=["recall"])
    provider = script(calls(MESSAGE), answer("Done."))
    pipe("Tell Marta\n")
    assert main(["--mode", "quiet"]) == 0
    tools = provider._script.requests[0][1]
    assert [t["function"]["name"] if "function" in t else t["name"] for t in tools] == ["recall", "read_archive"]
    assert "[no effects]" in capsys.readouterr().err


def test_the_chat_works_in_its_mode_and_names_it(script, pipe, capsys):
    provider = script(answer("Done."))
    pipe("Hi\n")
    assert main(["--mode", "professional", "--verbose"]) == 0
    system = provider.requests[0][0]["content"]
    assert system.startswith((PROJECT_ROOT / "SOUL.professional.md").read_text(encoding="utf-8").strip())
    assert "- meeting-notes: " in system
    assert " mode=professional identity=SOUL.professional.md]" in capsys.readouterr().err.splitlines()[0]


def test_the_chat_does_not_start_in_a_mode_that_is_not_there(script, pipe, capsys):
    provider = script(answer("x"))
    pipe("Hi\n")
    assert main(["--mode", "ufficio"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("iris: ") and "ufficio" in line
    assert provider.requests == []
