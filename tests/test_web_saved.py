"""Saved Conversations in the page: saved by itself, listed, opened again."""

import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from iris.harness.database import Database, DatabaseError
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.state_manager import StateManager
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.live_conversation import Closed, LiveConversation, NotSaved, Unsaved
from iris.schemas.context import ContextPolicy
from iris.schemas.effect import Shown
from iris.web.server import create_app
from iris.web.view import page
from iris.workspace.workspace import Workspace
from tests.fakes import Answering
from tests.modes import a_mode

HERE = "http://localhost:8700"
NOTE = ("save_note", {"content": "Risotto"})
MESSAGE = ("send_message", {"to": "Marta Rossi", "text": "Arrivo"})


WORK = a_mode("You are IRIS at work.", name="professional")


@pytest.fixture
def path(tmp_path):
    return tmp_path / "iris.sqlite3"


def opened(path, *steps, approve=True, controller=None, workspace=None):
    db = Database(path)
    spawn = Answering(approve=approve, timeout=10)
    provider = ScriptedProvider(steps or [answer("Ciao.")])
    spawn.live = LiveConversation(
        provider,
        a_mode("You are IRIS."),
        policy=ContextPolicy(),
        controller=controller or TurnController(),
        kept=kept_in(db),
        spawn=spawn,
        workspace=workspace,
    )
    spawn.live.provider = provider
    return spawn.live


def ask(live, text):
    live.ask(live.state().id, text)
    return seen(live)


def seen(live):
    return page(live.state(), live.known())


def without_numbers(exchanges):
    return [{**e, "asked": [{**m, "number": 0} for m in e["asked"]]} for e in exchanges]


@pytest.mark.parametrize("approve", [True, False])
def test_found_again_after_the_server(path, approve):
    first = opened(path, calls(NOTE, MESSAGE), answer("Fatto."), answer("Prego."), approve=approve)
    ask(first, "Avvisa Marta")
    before = ask(first, "Grazie")
    again = opened(path)
    [saved] = seen(again)["saved"]
    assert saved["title"] == "Avvisa Marta" and "202" in saved["date"]
    again.restart(again.state().id, saved["id"])
    view = seen(again)
    assert view["id"] == before["id"] and not view["unsaved"] and view["saved"] == []
    assert without_numbers(view["exchanges"]) == without_numbers(before["exchanges"])
    for name in ("records", "outbox"):
        assert view[name] == before[name]


def test_questions_on_files_are_found_again(path, tmp_path):
    workspace = Workspace(tmp_path / "files", "anna")
    workspace.create("appunti.md", b"SEGRETO di prima")
    workspace.create("vecchio.md", b"x")
    replaced = ("write_file", {"path": "appunti.md", "content": "Pane"})
    first = opened(path, calls(replaced), answer("Fatto."), workspace=workspace)
    ask(first, "Riscrivi")
    again = opened(path, calls(("delete_file", {"path": "vecchio.md"})), answer("No."), approve=False, workspace=workspace)
    again.restart(again.state().id, first.state().id)
    ask(again, "Cancella")
    last = opened(path, workspace=workspace)
    last.restart(last.state().id, again.state().id)
    asked = [a for e in last.state().exchanges for a in e.asked]
    assert [(a.shown.action, dict(a.shown.facts)["path"], a.shown.text, a.answer) for a in asked] == [
        ("replace_file", "appunti.md", "Pane", "yes"),
        ("delete_file", "vecchio.md", None, "no"),
    ]
    assert all(isinstance(a.shown, Shown) for a in asked)
    record = kept_in(Database(path)).states.read(again.state().id, 1000).record
    assert "SEGRETO" not in record and str(tmp_path) not in record
    assert [[(a["title"], a["facts"], a["file"]) for a in e["asked"]] for e in seen(last)["exchanges"]] == [
        [("File sostituito", [{"label": "File", "value": "appunti.md"}], None)],
        [("File non toccato", [{"label": "File", "value": "vecchio.md"}], None)],
    ]


def test_going_on_with_a_saved_one(path):
    first = opened(path, answer("Lo tengo a mente."))
    ask(first, "Il codice è 4471")
    again = opened(path, answer("Altro."), answer("4471"), answer("Ciao."))
    ask(again, "Cose di oggi")
    other = again.state().id
    again.restart(other, seen(again)["saved"][0]["id"])
    ask(again, "Che codice era?")
    contents = [m["content"] for m in again.provider.requests[-1][0]]
    assert any("4471" in c for c in contents) and not any("Cose di oggi" in c for c in contents)
    assert [s["title"] for s in seen(again)["saved"]] == ["Cose di oggi"]
    again.restart(again.state().id)
    ask(again, "Nuova")
    assert not any("4471" in m["content"] for m in again.provider.requests[-1][0])
    assert [s["title"] for s in seen(again)["saved"]] == ["Il codice è 4471", "Cose di oggi"]


def test_numbers_of_the_messages_are_new(path):
    first = opened(path, calls(MESSAGE), answer("Fatto."))
    ask(first, "Avvisa Marta")
    again = opened(path, calls(MESSAGE), answer("Fatto."), calls(MESSAGE), answer("Fatto."))
    ask(again, "Avvisa anche tu")
    again.restart(again.state().id, first.state().id)
    ask(again, "Ancora")
    numbers = [m["number"] for e in seen(again)["exchanges"] for m in e["asked"]]
    assert len(set(numbers)) == 2 and 1 not in numbers


def test_limit_told_is_the_one_that_stopped_the_run(path):
    first = opened(path, calls(NOTE), controller=TurnController(1))
    assert "1 turno" in ask(first, "Nota")["exchanges"][0]["answer"]
    again = opened(path, controller=TurnController(5))
    again.restart(again.state().id, first.state().id)
    assert "1 turno" in seen(again)["exchanges"][0]["answer"]


def block(path):
    other = sqlite3.connect(path)
    other.execute("CREATE TRIGGER full BEFORE INSERT ON sessions BEGIN SELECT RAISE(ABORT, 'x'); END")
    other.commit()
    return other


def test_a_save_that_fails_is_told_until_one_succeeds(path):
    live = opened(path)
    other = block(path)
    view = ask(live, "Uno")
    assert view["unsaved"] and view["exchanges"][0]["answer"] == "Ciao."
    other.execute("DROP TRIGGER full")
    other.commit()
    assert not ask(live, "Due")["unsaved"]
    assert len(StateManager(Database(path)).load(live.state().id).messages) == 4


def test_a_request_without_a_run_is_not_saved(path):
    live = opened(path, answer("Ciao."), RuntimeError("x"))
    ask(live, "Uno")
    live._open.loop.run = lambda request: 1 / 0
    assert not ask(live, "Due")["unsaved"]
    again = opened(path)
    again.restart(again.state().id, live.state().id)
    assert [e["request"] for e in seen(again)["exchanges"]] == ["Uno"]


def test_one_abandoned_while_working_is_not_saved(path):
    live = opened(path)
    jobs = []
    live._spawn = jobs.append
    live.ask(live.state().id, "Uno")
    live.restart(live.state().id)
    jobs[0]()
    assert seen(live)["saved"] == [] and seen(live)["exchanges"] == []


def test_not_there_any_more(path):
    live = opened(path)
    ask(live, "Uno")
    before = seen(live)
    with pytest.raises(NotSaved):
        live.restart(live.state().id, "niente")
    client = TestClient(create_app(live, 8700), base_url=HERE, headers={"origin": HERE})
    body = {"conversation": live.state().id, "saved": "niente"}
    response = client.post("/api/conversation", json=body)
    assert (response.status_code, response.json()) == (404, {"error": "not_saved"})
    assert seen(live) == before


def test_opened_through_the_server(path):
    first = opened(path)
    ask(first, "Uno")
    live = opened(path)
    client = TestClient(create_app(live, 8700), base_url=HERE, headers={"origin": HERE})
    body = {"conversation": live.state().id, "saved": first.state().id}
    state = client.post("/api/conversation", json=body).json()
    assert state["id"] == first.state().id and state["exchanges"][0]["request"] == "Uno"


@pytest.mark.parametrize("change", ["record = '{'", "messages = '{'"])
def test_one_that_cannot_be_read(path, change):
    first = opened(path)
    ask(first, "Uno")
    other = sqlite3.connect(path)
    other.execute(f"UPDATE sessions SET {change}")
    other.commit()
    live = opened(path)
    before = live.state().id
    client = TestClient(create_app(live, 8700), base_url=HERE, headers={"origin": HERE})
    response = client.post("/api/conversation", json={"conversation": before, "saved": first.state().id})
    assert (response.status_code, response.json()) == (503, {"error": "memory"}) and live.state().id == before


def test_the_open_one_chosen_again_changes_nothing(path):
    live = opened(path)
    ask(live, "Uno")
    before = live.state()
    live.restart(before.id, before.id)
    assert live.state() is before


def test_list_unknown_when_the_file_cannot_be_read(path):
    live = opened(path)
    live._kept.memory._db.close()
    assert seen(live)["saved"] is None


def test_one_changed_by_another_program_goes_on_as_a_new_one(path):
    first = opened(path)
    ask(first, "Uno")
    old = first.state().id
    other = opened(path)
    other.restart(other.state().id, old)
    ask(other, "Dalla chat")
    view = ask(first, "Due")
    assert view["id"] != old and not view["unsaved"]
    states = StateManager(Database(path))
    assert len(states.saved()) == 2
    texts = {name: "".join(m.content for m in states.load(name).messages) for name in (old, view["id"])}
    assert "Dalla chat" in texts[old] and "Due" in texts[view["id"]] and "Uno" in texts[view["id"]]
    ask(first, "Tre")
    assert first.state().id == view["id"] and len(states.saved()) == 2


def test_a_save_still_going_on_is_waited_for_by_the_next_conversation(path):
    live = opened(path)
    ask(live, "Uno")
    name = live.state().id
    states, writing, go_on = live._kept.states, threading.Event(), threading.Event()
    write = states.write

    def slow(*args):
        writing.set()
        assert go_on.wait(5)
        return write(*args)

    states.write = slow
    live._spawn = lambda job: threading.Thread(target=job, daemon=True).start()
    live.ask(name, "Due")
    assert writing.wait(5)
    states.write = write
    leaving = threading.Thread(target=lambda: live.restart(name), daemon=True)
    leaving.start()
    leaving.join(0.2)
    assert leaving.is_alive() and live.state().id == name
    go_on.set()
    leaving.join(5)
    live.restart(live.state().id, name)
    assert [e["request"] for e in seen(live)["exchanges"]] == ["Uno", "Due"]


def test_whether_the_open_one_can_be_found_again(path):
    live = opened(path)
    assert not seen(live)["kept"]
    live._open.loop.run = lambda request: 1 / 0
    assert not ask(live, "Uno")["kept"]
    other = opened(path)
    assert ask(other, "Due")["kept"]
    live.restart(live.state().id, other.state().id)
    assert seen(live)["kept"]


def test_at_most_fifty(path):
    live = opened(path)
    for n in range(52):
        ask(live, f"Numero {n}")
        live.restart(live.state().id)
    titles = [s["title"] for s in seen(live)["saved"]]
    assert len(titles) == 50 and titles[0] == "Numero 51"


# The change of Mode


def change(live):
    live.change_mode(live.state().id, WORK)


def system_text(live):
    return live.provider.requests[-1][0][0]["content"]


def chosen(path):
    return kept_in(Database(path)).choices.mode()


def test_a_change_of_mode_is_kept_and_so_is_the_conversation(path):
    live = opened(path)
    ask(live, "Uno")
    name = live.state().id
    change(live)
    assert chosen(path) == "professional"
    ask(live, "Due")
    again = opened(path)
    again.restart(again.state().id, name)
    assert [(e.request, e.mode) for e in again.state().exchanges] == [("Uno", "personal"), ("Due", "professional")]


def test_a_saved_one_is_opened_again_in_the_mode_in_use(path):
    ask(first := opened(path), "Uno")
    live = opened(path)
    change(live)
    live.restart(live.state().id, first.state().id)
    ask(live, "Due")
    assert live.mode() is WORK and system_text(live) == WORK.prompt
    assert [e.mode for e in live.state().exchanges] == ["personal", "professional"]


def test_no_change_of_mode_until_the_conversation_is_saved(path):
    live = opened(path)
    other = block(path)
    ask(live, "Uno")
    before, mode = live.state(), live.mode()
    with pytest.raises(Unsaved):
        change(live)
    assert live.state() is before and live.mode() is mode and chosen(path) is None
    live._open.loop.run = lambda request: 1 / 0
    ask(live, "Due")  # it fails: what was not saved still is not
    with pytest.raises(Unsaved):
        change(live)
    del live._open.loop.run
    other.execute("DROP TRIGGER full")
    other.commit()
    ask(live, "Tre")
    change(live)
    assert live.mode() is WORK


def test_a_failed_request_alone_does_not_keep_the_mode_from_changing(path):
    live = opened(path)
    ask(live, "Uno")
    live._open.loop.run = lambda request: 1 / 0
    ask(live, "Due")
    change(live)
    view = ask(live, "Tre")
    assert [e["request"] for e in view["exchanges"]] == ["Uno", "Due", "Tre"] and not view["unsaved"]


def test_a_choice_that_cannot_be_written_is_not_made(path):
    live = opened(path)
    ask(live, "Uno")
    before, mode = live.state(), live.mode()
    other = sqlite3.connect(path)
    other.execute("CREATE TRIGGER full BEFORE INSERT ON choices BEGIN SELECT RAISE(ABORT, 'x'); END")
    other.commit()
    with pytest.raises(DatabaseError):
        change(live)
    assert live.state() is before and live.mode() is mode and chosen(path) is None
    ask(live, "Due")
    assert system_text(live) == "You are IRIS." and live.state().exchanges[-1].mode == "personal"


class Held:
    """A method that says when it is called and then waits to be let go."""

    def __init__(self, owner, name):
        self.arrived, self.go = threading.Event(), threading.Event()
        real = getattr(owner, name)

        def held(*args):
            self.arrived.set()
            assert self.go.wait(5)
            return real(*args)

        setattr(owner, name, held)


class Meanwhile:
    """A job in a thread of its own; `end` gives the error it ended with, if any."""

    def __init__(self, job):
        self.error = None

        def run():
            try:
                job()
            except Exception as error:
                self.error = error

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def waits(self):
        self.thread.join(0.2)
        return self.thread.is_alive()

    def end(self):
        self.thread.join(5)
        assert not self.thread.is_alive()
        return self.error


@pytest.mark.parametrize("fails", [False, True])
def test_a_change_while_the_conversation_is_being_saved_waits_for_the_outcome(path, fails):
    live = opened(path)
    if fails:
        block(path)
    held = Held(live._kept.states, "write")
    live._spawn = lambda job: threading.Thread(target=job, daemon=True).start()
    live.ask(live.state().id, "Uno")
    assert held.arrived.wait(5)
    changing = Meanwhile(lambda: change(live))
    assert changing.waits() and live.mode().name == "personal"
    held.go.set()
    error = changing.end()
    if fails:
        assert isinstance(error, Unsaved) and live.mode().name == "personal" and chosen(path) is None
    else:
        assert error is None and live.mode() is WORK and live.state().kept


def test_a_change_while_another_conversation_is_being_opened_comes_too_late(path):
    ask(first := opened(path), "Uno")
    live = opened(path)
    held, old = Held(live._kept.states, "read"), live.state().id
    opening = Meanwhile(lambda: live.restart(old, first.state().id))
    assert held.arrived.wait(5)
    changing = Meanwhile(lambda: live.change_mode(old, WORK))
    assert changing.waits()
    held.go.set()
    assert opening.end() is None and isinstance(changing.end(), Closed)
    assert live.state().id == first.state().id and live.mode().name == "personal" and chosen(path) is None
    ask(live, "Due")
    assert system_text(live) == "You are IRIS."


def test_a_change_after_one_that_could_not_be_opened_is_made(path):
    live = opened(path)
    held, old = Held(live._kept.states, "read"), live.state().id
    opening = Meanwhile(lambda: live.restart(old, "niente"))
    assert held.arrived.wait(5)
    changing = Meanwhile(lambda: live.change_mode(old, WORK))
    held.go.set()
    assert isinstance(opening.end(), NotSaved) and changing.end() is None
    assert live.state().id == old and live.mode() is WORK


@pytest.mark.parametrize("action", ["ask", "restart", "close"])
def test_what_is_asked_during_a_change_comes_after_it(path, action):
    live = opened(path)
    held, old = Held(live._kept.choices, "choose"), live.state().id
    # Without `state`, which would wait too: the Run is pursued in the thread that asks.
    live._spawn = lambda job: job()
    changing = Meanwhile(lambda: live.change_mode(old, WORK))
    assert held.arrived.wait(5)
    jobs = {"ask": lambda: live.ask(old, "Uno"), "restart": lambda: live.restart(old), "close": live.close}
    acting = Meanwhile(jobs[action])
    assert acting.waits()
    held.go.set()
    assert changing.end() is None and acting.end() is None and live.mode() is WORK
    if action == "close":
        with pytest.raises(Closed):
            change(live)
        return
    if action == "restart":
        assert live.state().id != old
        ask(live, "Uno")
    assert system_text(live) == WORK.prompt
    assert [e.mode for e in live.state().exchanges] == ["professional"]
