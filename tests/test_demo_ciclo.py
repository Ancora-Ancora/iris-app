import sys

import pytest

from iris.demo_ciclo import main
from tests.test_approval import FakeStdin, TtyErr


def run(capsys, argv):
    assert main(argv) == 0
    return capsys.readouterr().out


def test_default_two_steps(capsys):
    out = run(capsys, [])
    assert "request 1: tools offered: recall, search_web, save_note, set_reminder, send_message" in out
    assert "turn 1: search_web done" in out
    assert "turn 2: save_note done" in out
    assert "turn 3: answer" in out
    assert "stop: completed" in out
    assert "answer: " in out
    assert "messages sent: 0" in out


@pytest.mark.parametrize(
    "mode, stop",
    [
        ("limite", "max_turns"),
        ("diniego", "denied"),
        ("errore", "error"),
        ("tempo", "max_time"),
        ("costo", "max_cost"),
    ],
)
def test_each_stop_reason(capsys, mode, stop):
    out = run(capsys, [mode])
    assert f"stop: {stop}" in out
    assert "answer: " in out
    assert "messages sent: 0" in out


def test_limit_has_three_turns(capsys):
    out = run(capsys, ["limite"])
    assert "turn 3: search_web done" in out
    assert "turn 4" not in out
    assert "I stopped before finishing: the limit of 3 turns was reached." in out


def test_denied_shows_question(capsys):
    out = run(capsys, ["diniego"])
    assert "-> n" in out
    assert "question: " in out


def test_denied_answer_says_the_message_was_not_sent(capsys):
    out = run(capsys, ["diniego"])
    assert "answer: I did not send the message: it was not approved." in out


def test_error_text(capsys):
    out = run(capsys, ["errore"])
    assert "simulated failure: the model is unreachable" in out
    assert "I stopped before finishing: the model could not be reached." in out


def terminal(monkeypatch, typed):
    monkeypatch.setattr(sys, "stdin", FakeStdin(typed))
    monkeypatch.setattr(sys, "stderr", TtyErr())


def test_ask_yes(monkeypatch, capsys):
    terminal(monkeypatch, "s\n")
    out = run(capsys, ["chiedi"])
    assert "messages sent: 1" in out
    assert "answer: I sent the message." in out
    assert "stop: completed" in out
    assert "question: " not in out


def test_ask_other_answer(monkeypatch, capsys):
    terminal(monkeypatch, "\n")
    out = run(capsys, ["chiedi"])
    assert "messages sent: 0" in out
    assert "answer: I did not send the message: it was not approved." in out
    assert "stop: denied" in out


def test_unknown_argument():
    with pytest.raises(SystemExit) as stop:
        main(["boh"])
    assert stop.value.code == 2
