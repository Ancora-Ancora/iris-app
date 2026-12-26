"""Recorded Runs: the measures of a period, the Trace, whose they are, and the commands that write them."""

import io
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from iris import agent_hello, chat, demo_verifica
from iris.config import load_settings
from iris.files import Files
from iris.harness import gateway
from iris.harness.database import Database
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.kept import open_kept
from iris.runtime import telemetry
from iris.runtime.telemetry import Telemetry, money
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.media import text_of
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult
from tests.draw_fixtures import MEDIA

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone(timedelta(hours=1)))
TURNS = [
    Turn(1, [ToolCall("c", "save_note", '{"content": "è"}')], [ToolResult("c", "", "blank")], None, Usage(5, 1), "tool_calls"),
    Turn(2, [], [], "Fatto\ud800", Usage(5, 1)),
]
NOTE = ("save_note", {"content": "Latte"})


def run(name, *, ago=timedelta(0), seconds=2, turns=TURNS, usage=Usage(10, 2), reason=StopReason.COMPLETED):
    ended = NOW - ago
    return AgentRun(name, turns, "Fatto\ud800", reason, usage, ended - timedelta(seconds=seconds), ended)


def of(db=None, owner="local"):
    return Telemetry(db or Database(), owner, lambda: NOW)


def test_found_again_by_another_program(tmp_path):
    path = tmp_path / "iris.sqlite3"
    of(Database(path)).record(run("abc-1"), request="Salva", model="m", cost=Decimal("0.00028"))
    recorded, found = of(Database(path)).trace("abc")
    assert found == replace(run("abc-1"), turns=[TURNS[0], replace(TURNS[1], message="Fatto\ufffd")], final_message="Fatto\ufffd")
    assert (recorded.request, recorded.model, recorded.cost) == ("Salva", "m", Decimal("0.00028"))
    assert (recorded.turns, recorded.seconds, recorded.ended_at) == (2, 2, NOW)


def test_only_the_run_of_the_contract():
    runs = of()
    runs.record(run("a"))
    [recorded] = runs.latest()
    assert (recorded.request, recorded.model, recorded.cost) == (None, None, None)


def test_summary_of_the_period():
    runs = of()
    for name, days, seconds in (("a", 1, 2), ("b", 2, 8), ("c", 40, 100)):
        runs.record(run(name, ago=timedelta(days=days), seconds=seconds), cost=Decimal("0.1"))
    runs.record(run("d", ago=timedelta(days=3), seconds=5, turns=TURNS[:1], reason=StopReason.MAX_TURNS))
    assert runs.summary(timedelta(days=7)) == {
        "runs": 3, "input_tokens": 30, "output_tokens": 6, "duration_p50": 5, "duration_max": 8,
        "turns_mean": pytest.approx(5 / 3), "stop_reason": {"completed": 2, "max_turns": 1},
        "cost": Decimal("0.2"), "runs_without_cost": 1,
    }  # fmt: skip


def test_ends_of_the_period():
    runs = of()
    for name, ago in (("now", 0), ("start", 60), ("later", -1)):
        runs.record(run(name, ago=timedelta(seconds=ago)))
    assert runs.summary(timedelta(seconds=60))["runs"] == 1


def test_no_run():
    summary = of().summary(timedelta(days=7))
    assert summary["runs"] == summary["input_tokens"] == 0 and summary["stop_reason"] == {}
    assert summary["duration_p50"] is summary["duration_max"] is summary["turns_mean"] is None


def test_two_owners():
    db = Database()
    a, b = of(db, "a"), of(db, "b")
    a.record(run("same"), request="di a")
    b.record(run("same"), request="di b"), b.record(run("other"))
    assert [r.request for r in a.latest()] == ["di a"] and a.summary(timedelta(days=1))["runs"] == 1
    assert a.trace("same")[0].request == "di a"
    with pytest.raises(LookupError):
        a.trace("other")


def test_latest_first_and_recorded_once():
    runs = of()
    for name, ago in (("a", 3), ("b", 1), ("c", 2), ("a", 0)):
        runs.record(run(name, ago=timedelta(hours=ago)))
    assert [r.run_id for r in runs.latest()] == ["a", "b", "c"] and len(runs.latest(2)) == 2


@pytest.mark.parametrize("start,why", [("", "no run"), ("x", "no run"), ("a%", "no run"), ("a", "more than one")])
def test_not_one_run(start, why):
    runs = of()
    runs.record(run("a1")), runs.record(run("a2"))
    with pytest.raises(LookupError, match=why):
        runs.trace(start)


def test_a_run_in_progress_is_refused():
    with pytest.raises(ValueError):
        of().record(replace(run("a"), ended_at=None))


@pytest.mark.parametrize("amount,text", [("0.000280", "0.00028"), ("0", "0"), ("10", "10"), ("0E-8", "0"), ("1E+2", "100")])
def test_money(amount, text):
    assert money(Decimal(amount)) == text


# the commands


@pytest.fixture
def model(monkeypatch, registry_snapshot):
    def use(*steps):
        gateway.register_provider("scripted", lambda settings: ScriptedProvider(steps))
        monkeypatch.setenv("IRIS_PROVIDER", "scripted")
        monkeypatch.setenv("IRIS_MODEL", "m")

    return use


def test_a_request_is_recorded(model, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_PRICES", "m=1/2")
    model(calls(NOTE), answer("Fatto."))
    assert agent_hello.main(["Salva", "latte"]) == 0
    [recorded] = open_kept(load_settings()).runs.latest()
    assert (recorded.request, recorded.model, recorded.turns) == ("Salva latte", "m", 2)
    assert recorded.cost == (recorded.input_tokens + 2 * recorded.output_tokens) / Decimal(1_000_000)
    capsys.readouterr()
    assert telemetry.main([]) == 0
    out = capsys.readouterr().out
    assert "last 7 days: 1 runs (completed 1)" in out and "Salva latte" in out and recorded.run_id[:8] in out
    assert telemetry.main([recorded.run_id[:8]]) == 0
    out = capsys.readouterr().out
    assert "turn 1" in out and 'call: save_note {"content": "Latte"}' in out and "done: {" in out and "turn 2" in out
    assert telemetry.main(["zzz"]) == 1
    assert "no run begins with zzz" in capsys.readouterr().err


def test_each_line_of_the_chat_has_its_own_budget(model, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_BUDGET_MAX_TOKENS", "1")
    model(answer("Ciao."))
    monkeypatch.setattr("sys.stdin", io.StringIO("Uno\nDue\n"))
    assert chat.main([]) == 0
    assert capsys.readouterr().out == "Ciao.\nCiao.\n"
    assert [r.request for r in open_kept(load_settings()).runs.latest()] == ["Due", "Uno"]


def test_limit_in_money_without_a_price(model, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_BUDGET_MAX_COST", "1")
    model(answer("Ciao."))
    assert agent_hello.main(["Ciao"]) == 0
    assert "stop: max_cost (spending limit of $1 (the model m has no price in IRIS_PRICES))" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["agent_hello", "chat"])
def test_a_run_that_cannot_be_recorded(model, monkeypatch, capsys, command):
    path = load_settings().db_path
    open_kept(load_settings())
    other = sqlite3.connect(path)
    other.execute("CREATE TRIGGER full BEFORE INSERT ON runs BEGIN SELECT RAISE(ABORT, 'disk full'); END")
    other.commit()
    model(answer("Ciao."))
    monkeypatch.setattr("sys.stdin", io.StringIO("Uno\n"))
    assert (agent_hello.main(["Uno"]) if command == "agent_hello" else chat.main([])) == 0
    seen = capsys.readouterr()
    assert seen.out == "Ciao.\n" and "this run is not recorded" in seen.err


def test_unknown_costs_are_told(model, capsys):
    model(answer("Ciao."))
    agent_hello.main(["Uno"])
    capsys.readouterr()
    telemetry.main(["--days", "1"])
    out = capsys.readouterr().out
    assert "cost: unknown" in out and "cost unknown: Uno" in out


def test_no_run_yet(capsys):
    assert telemetry.main([]) == 0 and capsys.readouterr().out.strip() == "last 7 days: 0 runs"


def test_budget_demo(capsys):
    assert demo_verifica.main(["budget"]) == 0
    out = capsys.readouterr().out
    for text in ("2200 tokens, $0.00028, used up: cost", "BudgetExhausted: ", "unchanged: True", "cost None, not zero",
                 "with the limit: 0 requests sent"):  # fmt: skip
        assert text in out
    assert out.count("stop: max_cost") == 2


def test_two_runs_in_the_command(model, capsys):
    model(answer("Ciao."))
    agent_hello.main(["Prima"]), agent_hello.main(["Seconda"])
    capsys.readouterr()
    telemetry.main([])
    out = capsys.readouterr().out
    assert out.index(": Seconda") < out.index(": Prima") and "0.0 s" not in out and "2 runs" in out


def test_identifier_of_two_runs(capsys):
    runs = open_kept(load_settings()).runs
    runs.record(run("a1")), runs.record(run("a2"))
    assert telemetry.main(["a"]) == 1
    assert "more than one run begins with a" in capsys.readouterr().err


def test_tokens_of_each_turn_are_printed(capsys):
    open_kept(load_settings()).runs.record(run("a1"))
    assert telemetry.main(["a1"]) == 0
    assert capsys.readouterr().out.count(": 5+1 tokens") == 2


def test_a_long_request_is_shortened(capsys):
    open_kept(load_settings()).runs.record(run("a1"), request="a" * 5000)
    telemetry.main([])
    assert "a" * 201 not in capsys.readouterr().out


def test_what_the_model_is_told_of_a_file_is_not_shown(tmp_path):
    files = Files(tmp_path / "files", "anna")
    names = [files.attach(n, (MEDIA / n).read_bytes()) for n in ("lineare.pdf", "appunti.png")]
    names.append(files.attach("nota [1]; b.pdf", (MEDIA / "tabella.pdf").read_bytes()))
    shown = telemetry.shortened(text_of(files.content("Riassumi", names)))
    assert shown == "Riassumi\n\n[attached: lineare.pdf]\n[attached: nota [1]; b.pdf]\n[image: appunti.png]"


def test_an_unforeseen_failure_to_record_keeps_the_answer(model, capsys):
    model(LLMResponse("Ciao.", [], Usage(2**63, 1), "stop"))
    assert agent_hello.main(["Uno"]) == 0
    seen = capsys.readouterr()
    assert seen.out == "Ciao.\n" and "this run is not recorded" in seen.err


@pytest.mark.parametrize("command", ["agent_hello", "chat"])
def test_summaries_are_charged_in_the_commands(model, monkeypatch, capsys, command):
    """Ten tokens for each request: the answer, the summary and, in one Run, the call."""
    monkeypatch.setenv("IRIS_PRICES", "m=1/1")
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "0")
    monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
    long = LLMResponse("bla " * 400, [], Usage(10, 0), "stop")
    note = calls(NOTE)
    steps = [LLMResponse("", note.tool_calls, Usage(10, 0), "tool_calls")] if command == "agent_hello" else [long]
    model(*steps, LLMResponse("Breve.", [], Usage(10, 0), "stop"), LLMResponse("Fine.", [], Usage(10, 0), "stop"))
    monkeypatch.setattr("sys.stdin", io.StringIO("Uno\nDue\n"))
    agent_hello.main(["Uno"]) if command == "agent_hello" else chat.main([])
    costs = [r.cost for r in open_kept(load_settings()).runs.latest()]
    assert costs[0] == Decimal("0.00002" if command == "chat" else "0.00003")
