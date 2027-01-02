"""The view Esecuzioni: what each request did and cost, and a Run Turn by Turn."""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from iris.accounts import Accounts
from iris.harness.database import Database
from iris.harness.now import local_now
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.live_conversation import LiveConversation
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Price, ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult
from iris.web import texts
from iris.web.server import create_app
from iris.web.view import page, trace
from tests.fakes import Answering
from tests.modes import a_mode

HERE = "http://localhost:8700"
PRICES = {"m": Price(Decimal(1), Decimal(4))}
NOTE = ("save_note", {"content": "Risotto"})
BAD = ("set_reminder", {"text": "x", "due_at": "domani"})
MESSAGE = ("send_message", {"to": "Marta Rossi", "text": "Arrivo"})


def used(response, usage=Usage(1000, 100)):
    return LLMResponse(response.content, response.tool_calls, usage, response.finish_reason)


def opened(*steps, approve=True, db=None, usage=Usage(1000, 100), model="m", policy=ContextPolicy(), **limits):
    kept = kept_in(db or Database())
    spawn = Answering(approve=approve, timeout=10)
    spawn.live = LiveConversation(
        ScriptedProvider([used(s, usage) for s in steps or [answer("Ciao.")]]),
        a_mode("You are IRIS."),
        policy=policy,
        controller=TurnController(clock=FakeClock(local_now())),  # no second passes during a Run
        kept=kept,
        accounts=Accounts(kept.runs, model, **{"prices": PRICES, **limits}),
        spawn=spawn,
    )
    return spawn.live


def ask(live, text="Uno"):
    live.ask(live.state().id, text)
    return seen(live)


def seen(live):
    return page(live.state(), live.known())


def client(live):
    return TestClient(create_app(live, 8700), base_url=HERE, headers={"origin": HERE})


def test_run_turn_by_turn():
    live = opened(calls(NOTE, BAD), answer("Fatto."))
    [line] = ask(live, "Salva")["runs"]["list"]
    assert line["title"] == "Salva" and "202" in line["when"]
    assert line["more"] == "Finita, 2 turni, 2.200 token, meno di 1 s, 0,0028 $"
    shown = client(live).get(f"/api/runs/{line['id']}").json()
    assert [t["title"] for t in shown["turns"]] == ["Turno 1, 1.100 token", "Turno 2, 1.100 token"]
    note, bad = shown["turns"][0]["calls"]
    assert (note["name"], note["arguments"], note["status"]) == ("save_note", '{"content": "Risotto"}', "Riuscita")
    assert "Risotto" in note["outcome"] and bad["status"] == "Non riuscita" and "due_at" in bad["outcome"]
    assert shown["turns"][1] == {"title": "Turno 2, 1.100 token", "message": "Fatto.", "calls": []}


def test_the_last_first_also_of_another_conversation():
    live = opened()
    ask(live, "Uno")
    live.restart(live.state().id)
    view = ask(live, "Due")
    assert [r["title"] for r in view["runs"]["list"]] == ["Due", "Uno"]
    assert view["runs"]["week"] == "2 richieste, 2.200 token\n0,0028 $\nDurata mediana meno di 1 s, massima meno di 1 s"


def test_cost_unknown():
    view = ask(opened(prices={}))["runs"]
    assert "costo sconosciuto" in view["list"][0]["more"] and "Costo sconosciuto" in view["week"]


def test_some_costs_unknown():
    db = Database()
    ask(opened(db=db)), ask(opened(db=db, prices={}))
    assert "0,0014 $, più 1 richiesta di costo sconosciuto" in seen(opened(db=db))["runs"]["week"]


def test_nothing_yet():
    assert seen(opened())["runs"] == {"readable": True, "week": None, "list": []}


@pytest.mark.parametrize("limits", [{"max_cost": Decimal("0.001")}, {"max_tokens": 500}])
def test_spending_limit_told(limits):
    exchange = ask(opened(calls(NOTE), **limits))["exchanges"][0]
    assert exchange["answer"] == "Mi sono fermata prima di finire: ho raggiunto il limite di spesa della richiesta."
    assert exchange["stopped"] and len(exchange["steps"]) == 1 and "spending limit" in exchange["details"]


def test_spending_limit_without_a_price():
    exchange = ask(opened(max_cost=Decimal(1), prices={}))["exchanges"][0]
    assert "limite di spesa" in exchange["answer"] and "IRIS_PRICES" in exchange["details"]


def test_each_request_has_its_own_budget():
    live = opened(max_tokens=1)
    ask(live)
    assert ask(live, "Due")["exchanges"][1]["answer"] == "Ciao."


def test_a_denied_message_in_the_trace():
    live = opened(calls(MESSAGE), answer("Va bene."), approve=False)
    [line] = ask(live)["runs"]["list"]
    assert line["more"].startswith("Chiusa dopo il tuo no")
    assert trace(live.trace(line["id"]))["turns"][0]["calls"][0]["status"] == "Negata"


@pytest.mark.parametrize("tool", ["write_file", "edit_file", "delete_file", "crea_documento"])
def test_the_names_of_two_files_never_read_the_same_in_the_trace(tool):
    """Word for word, so nothing is put between quotes: what cannot be told by eye is in the codes of JSON."""

    def traced(name):
        call = ToolCall("c", tool, f'{{"path": "{name}",\n "nota": "città"}}')
        content = name if tool == "crea_documento" else f'{{"deleted": "{name}"}}'
        turn = Turn(1, [call], [ToolResult("c", content)], None)
        [shown] = trace(AgentRun("r", [turn], "", StopReason.COMPLETED, Usage(1, 1), local_now(), local_now()))["turns"][0]["calls"]
        return shown["arguments"], shown["outcome"]

    composed, apart, selector = traced("caffè.md"), traced("caffe\u0300.md"), traced("caffè\ufe0f.md")
    assert composed[0] == '{"path": "caffè.md",\n "nota": "città"}'
    assert apart[0] == '{"path": "caffe\\u0300.md",\n "nota": "città"}'
    assert selector[0] == '{"path": "caffè\\ufe0f.md",\n "nota": "città"}'
    for (_, outcome), name in ((composed, "caffè.md"), (apart, r"caffe\u0300.md"), (selector, r"caffè\ufe0f.md")):
        assert name in outcome


def test_an_abandoned_run_is_not_there():
    live = opened()
    jobs = []
    live._spawn = jobs.append
    live.ask(live.state().id, "Uno")
    live.restart(live.state().id)
    jobs[0]()
    assert seen(live)["runs"]["list"] == []


@pytest.mark.parametrize("name", ["niente", "%", "a/b"])
def test_run_not_there(name):
    live = opened()
    ask(live)
    assert client(live).get(f"/api/runs/{name}").status_code == 404


def test_only_the_whole_identifier():
    live = opened()
    [line] = ask(live)["runs"]["list"]
    response = client(live).get(f"/api/runs/{line['id'][:8]}")
    assert (response.status_code, response.json()) == (404, {"error": "not_there"})


def test_a_run_that_cannot_be_recorded(caplog):
    live = opened()
    with live._kept.runs._db.transaction() as run:
        run.execute("CREATE TRIGGER full BEFORE INSERT ON runs BEGIN SELECT RAISE(ABORT, 'x'); END")
    view = ask(live)
    assert view["exchanges"][0]["answer"] == "Ciao." and view["runs"]["list"] == []
    assert "could not be recorded" in caplog.text


def test_file_that_cannot_be_read():
    live = opened()
    live._kept.memory._db.close()
    assert seen(live)["runs"] == {"readable": False, "week": None, "list": []}


@pytest.mark.parametrize("value,text", [
    ("0", "0 $"), ("0.00001", "meno di 0,0001 $"), ("0.03124", "0,0312 $"), ("12", "12 $"), ("0.5", "0,5 $"), ("10", "10 $"),
])  # fmt: skip
def test_cost_text(value, text):
    assert texts.cost(Decimal(value)) == text


@pytest.mark.parametrize("seconds,text", [(0.2, "meno di 1 s"), (59, "59 s"), (72, "1 min 12 s"), (3700, "1 h 1 min")])
def test_duration_text(seconds, text):
    assert texts.duration(seconds) == text


@pytest.mark.parametrize("usage,model", [(Usage(2**63, 1), "m"), (Usage(1, 1), "m\ud800")])
def test_an_unforeseen_failure_to_record_keeps_the_answer(usage, model):
    live = opened(usage=usage, model=model)
    view = ask(live)
    assert view["exchanges"][0]["answer"] == "Ciao." and not live.state().working


def test_an_unreadable_run_hides_nothing_else():
    live = opened()
    ask(live)
    live.restart(live.state().id)
    with live._kept.runs._db.transaction() as run:
        run.execute("UPDATE runs SET stop_reason = 'unknown'")
    view = seen(live)
    assert view["memory"]["readable"] and view["saved"] and not view["runs"]["readable"]


def test_a_long_request_is_shortened_in_the_list():
    live = opened()
    [line] = ask(live, "a" * 5000)["runs"]["list"]
    assert len(line["title"]) <= 201 and line["title"].endswith("…")


def test_the_stop_is_told_in_italian():
    live = opened(calls(NOTE), max_tokens=500)
    [line] = ask(live)["runs"]["list"]
    assert trace(live.trace(line["id"]))["stop"] == "Fermata al limite di spesa. Dettagli: spending limit of 500 tokens"


def test_summaries_are_charged_in_the_page():
    live = opened(answer("bla " * 90), answer("Breve."), answer("Fine."), policy=ContextPolicy(compact_threshold=0, keep_recent=0))
    ask(live, "Uno " * 40), ask(live, "Due")
    assert live._kept.runs.latest()[0].cost == Decimal("0.0028")  # the summary and the answer
