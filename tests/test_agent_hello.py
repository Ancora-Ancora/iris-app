import json
from datetime import datetime, timedelta, timezone

import pytest

import iris.agent_hello
from iris.agent_hello import main
from iris.harness.gateway import ProviderError
from iris.harness.scripted import ScriptedProvider, answer, calls

NOW = datetime(2026, 12, 17, 22, 0, tzinfo=timezone(timedelta(hours=1)))
SEARCH = ("search_web", {"query": "python"})
NOTE = ("save_note", {"content": "Buy milk"})
MESSAGE = ("send_message", {"to": "marta", "text": "Arrivo alle 8"})


@pytest.fixture(autouse=True)
def fixed(tmp_path, monkeypatch, fake_provider):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(iris.agent_hello, "_now", lambda: NOW)


@pytest.fixture
def script(monkeypatch):
    def install(*steps):
        provider = ScriptedProvider(steps)
        monkeypatch.setattr(iris.agent_hello, "create_provider", lambda settings: provider)
        return provider

    return install


@pytest.fixture
def ask(monkeypatch):
    asked = []

    def fake(description):
        asked.append(description)
        return True

    monkeypatch.setattr(iris.agent_hello, "ask_on_terminal", fake)
    return asked


def two_steps():
    return [calls(SEARCH), calls(NOTE), answer("All done.")]


def test_task_completed(script, ask, capsys):
    script(*two_steps())
    assert main(["Search and note"]) == 0
    assert capsys.readouterr().out == "All done.\n"


def test_lines_of_a_run(script, ask, capsys):
    script(*two_steps())
    main(["Search and note"])
    err = capsys.readouterr().err
    lines = err.splitlines()
    assert lines[:4] == [
        "turn 1: search_web done",
        "turn 2: save_note done",
        "turn 3: answer",
        "stop: completed",
    ]
    assert "[effects, simulated and not kept]" in lines
    assert any(line.startswith("  note ") and "Buy milk" in line for line in lines)


def test_run_stopped_by_a_limit(script, ask, capsys):
    script(calls(SEARCH))
    assert main(["--max-turns", "2", "Search"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("I stopped before finishing: the limit of 2 turns")
    assert "stop: max_turns (limit of 2 turns)" in captured.err
    assert captured.err.count("search_web done") == 2


def test_provider_fails_at_second_request(script, ask, capsys):
    script(calls(SEARCH), ProviderError("boom"))
    assert main(["Search"]) == 1
    captured = capsys.readouterr()
    assert "the model could not be reached" in captured.out
    assert "stop: error (boom)" in captured.err


def test_provider_fails_at_first_request(script, ask, capsys):
    script(ProviderError("down"))
    assert main(["Search"]) == 1
    captured = capsys.readouterr()
    assert "No action was taken." in captured.out
    assert "[no effects]" in captured.err
    assert "stop: error (down)" in captured.err


def test_invalid_limit(script, ask, capsys):
    provider = script(answer("x"))
    assert main(["--max-turns", "0", "Search"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ") and len(err.splitlines()) == 1
    assert provider.requests == []


def test_missing_request_is_a_usage_error(script):
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2


def test_trace(script, ask, capsys):
    script(*two_steps())
    main(["--trace", "Search and note"])
    captured = capsys.readouterr()
    assert captured.out == "All done.\n"
    start = captured.err.index("{")
    data, _ = json.JSONDecoder().raw_decode(captured.err[start:])
    assert data["stop_reason"] == "completed"
    assert len(data["turns"]) == 3
    assert {"run_id", "usage", "started_at", "ended_at"} <= data.keys()
    names = [[c["name"] for c in t["proposed_calls"]] for t in data["turns"]]
    assert names == [["search_web"], ["save_note"], []]
    for turn in data["turns"]:
        ids = [c["id"] for c in turn["proposed_calls"]]
        assert [r["call_id"] for r in turn["results"]] == ids
        assert all(r["error"] is None for r in turn["results"])
    assert data["turns"][2]["message"] == "All done."


def test_trace_escapes_control_characters(script, ask, capsys):
    script(*two_steps()[:2], answer("a\u202eb\x85c"))
    main(["--trace", "Search and note"])
    err = capsys.readouterr().err
    assert "\u202e" not in err and "\x85" not in err
    assert "\\u202e" in err and "\\u0085" in err


def test_verbose_prints_run_id(script, ask, capsys):
    script(*two_steps())
    main(["--verbose", "Search and note"])
    err = capsys.readouterr().err
    assert err.startswith("[provider=")
    assert "[run_id=" in err


def test_deny_without_asking(script, ask, capsys):
    script(calls(MESSAGE), answer("ignored"))
    assert main(["--nega", "Tell Marta"]) == 0
    captured = capsys.readouterr()
    assert ask == []
    assert "stop: denied" in captured.err
    assert "[no effects]" in captured.err


def test_call_proposed_after_a_denial_is_shown_as_not_run(script, ask, capsys):
    script(calls(MESSAGE), calls(MESSAGE))
    assert main(["--nega", "Tell Marta"]) == 0
    err = capsys.readouterr().err
    assert "turn 1: send_message denied" in err
    assert "turn 2: send_message not run" in err
    assert "failed" not in err
