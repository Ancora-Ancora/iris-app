"""What is kept, in the page: earlier Records and messages, and the view of the memory."""

import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from iris.effects import effect_lines
from iris.harness.database import Database
from iris.harness.memory import MemoryStore
from iris.harness.state_manager import StateManager
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.kept import Kept
from iris.live_conversation import LiveConversation
from iris.mock_backend.sqlite_store import SqliteStore
from iris.schemas.context import ContextPolicy
from iris.schemas.memory import MemoryEntry
from iris.web.server import create_app
from iris.web.view import page
from tests.fakes import Answering

HERE = "http://localhost:8700"
NOTE = ("save_note", {"content": "Risotto\nfunghi"})
PROFILE = ("update_profile", {"preferences": {"città": "Valencia"}, "known_people": {"Marta": "sorella"},
                              "stable_facts": ["Ha un cane"]})  # fmt: skip
MEMORY = ("remember", {"content": "Piscina il lunedì", "kind": "event"})


@pytest.fixture
def db():
    return Database()


def opened(db, *steps, approve=True):
    spawn = Answering(approve=approve, timeout=10)
    spawn.live = LiveConversation(
        ScriptedProvider(steps or [answer("x")]),
        "You are IRIS.",
        policy=ContextPolicy(),
        controller=TurnController(),
        kept=Kept(SqliteStore(db, "local"), MemoryStore(db), StateManager(db)),
        spawn=spawn,
    )
    return spawn.live


def ask(live, text="Fai"):
    live.ask(live.state().id, text)
    return seen(live)


def seen(live):
    return page(live.state(), live.known())


def titles(entries):
    return [e["title"] for e in entries]


def test_nothing_of_the_initial_content_is_earlier(db):
    view = seen(opened(db))
    assert view["records"]["earlier"] == [] and view["outbox"]["earlier"] == []


def test_records_and_messages_of_another_program(db):
    message = ("send_message", {"to": "Marta Rossi", "text": "Arrivo"})
    reminder = ("set_reminder", {"text": "Dentista", "due_at": "2027-03-03T15:00:00+01:00"})
    first = ask(opened(db, calls(NOTE, reminder, message), answer("Fatto.")))
    assert first["records"]["earlier"] == [] and titles(first["records"]["notes"]) == ["Risotto"]
    view = seen(opened(db))
    assert titles(view["records"]["earlier"]) == ["Dentista", "Risotto"]
    assert "3 marzo 2027" in view["records"]["earlier"][0]["text"]
    assert view["records"]["earlier"][1]["text"] == "funghi"
    assert view["records"]["notes"] == []
    assert [(e["title"], e["text"]) for e in view["outbox"]["earlier"]] == [("Marta Rossi", "Arrivo")]
    everything = view["records"]["earlier"] + view["outbox"]["earlier"]
    assert all(e["exchange"] is None for e in everything)


def test_a_new_conversation_keeps_the_records_and_the_profile(db):
    live = opened(db, calls(NOTE, PROFILE), answer("Fatto."), answer("Valencia."))
    ask(live, "Una cosa segreta")
    live.restart(live.state().id)
    view = seen(live)
    assert view["exchanges"] == [] and titles(view["records"]["earlier"]) == ["Risotto"]
    ask(live, "Dove vivo?")
    request = json.dumps(live._open.provider._provider.requests[-1][0], ensure_ascii=False)
    assert "Valencia" in request and "segreta" not in request


def test_the_memory_and_its_steps(db):
    view = ask(opened(db, calls(PROFILE, MEMORY, ("recall", {"query": "piscina"})), answer("Fatto.")))
    memory = view["memory"]
    assert memory["readable"] is True
    pairs = {name: [(e["title"], e["text"]) for e in memory[name]] for name in ("preferences", "people", "facts")}
    assert pairs == {
        "preferences": [("città", "Valencia")], "people": [("Marta", "sorella")], "facts": [("Ha un cane", None)],
    }  # fmt: skip
    [entry] = memory["memories"]
    assert entry["title"] == "Piscina il lunedì" and entry["text"].startswith("Evento, ")
    assert [(s["text"], s["detail"]) for s in view["exchanges"][0]["steps"]] == [
        ("Ha aggiornato quello che sa di te", "città: Valencia\nMarta: sorella\nHa un cane"),
        ("Ha aggiunto un ricordo", "Piscina il lunedì"),
        ("Ha cercato tra i ricordi", "Piscina il lunedì"),
    ]


def test_steps_of_the_memory_that_fail(db):
    view = ask(opened(db, calls(("update_profile", {}), ("remember", {"content": "a"})), answer("No.")))
    assert [s["text"] for s in view["exchanges"][0]["steps"]] == ["Profilo non aggiornato", "Ricordo non salvato"]


def test_latest_fifty_newest_first(db):
    memory = MemoryStore(db)
    for n in range(55):
        memory.remember(MemoryEntry(content=f"m{n}", kind="other", source="s"))
    shown = seen(opened(db))["memory"]["memories"]
    assert titles(shown) == [f"m{n}" for n in range(54, 4, -1)]
    assert shown[0]["text"].startswith("other, ")


def test_what_another_program_writes_appears(db):
    live = opened(db)
    assert seen(live)["memory"]["preferences"] == []
    MemoryStore(db).update_profile("local", {"preferences": {"dieta": "vegana"}})
    assert titles(seen(live)["memory"]["preferences"]) == ["dieta"]


def test_a_file_that_fails_does_not_stop_the_page(db):
    live = opened(db)
    client = TestClient(create_app(live, 8700), base_url=HERE, headers={"origin": HERE})
    assert client.get("/api/conversation").json()["memory"]["readable"] is True
    db.close()
    response = client.get("/api/conversation")
    assert response.status_code == 200
    assert response.json()["memory"] == {
        "readable": False, "preferences": [], "people": [], "facts": [], "memories": [],
    }  # fmt: skip


def test_without_anything_kept_the_memory_is_empty():
    live = LiveConversation(
        ScriptedProvider([answer("x")]), "I", policy=ContextPolicy(), controller=TurnController()
    )
    assert seen(live)["memory"]["memories"] == []


def test_effects_of_every_conversation_of_the_command(db):
    live = opened(db, calls(NOTE, PROFILE), answer("Fatto."))
    ask(live)
    live.restart(live.state().id)
    assert len(effect_lines(*live.close())) == 4


def test_a_new_conversation_refused_when_the_file_fails(db):
    live = opened(db)
    client = TestClient(create_app(live, 8700), base_url=HERE, headers={"origin": HERE})
    before = live.state().id
    db.close()
    response = client.post("/api/conversation", json={"conversation": before})
    assert (response.status_code, response.json()) == (503, {"error": "memory"})
    assert live.state().id == before


def test_a_file_in_use_does_not_hold_the_page(tmp_path):
    path = tmp_path / "i.sqlite3"
    live = opened(Database(path))
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    before = time.monotonic()
    live.restart(live.state().id)
    assert seen(live)["memory"]["readable"] is True
    assert time.monotonic() - before < 1
