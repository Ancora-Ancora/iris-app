"""Checkpoints: messages and Archive of a Conversation, for each Owner, in the file."""

import json
import sqlite3

import pytest

from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database, DatabaseError
from iris.harness.state_manager import Changed, Checkpoint, StateManager
from iris.schemas.context import Message
from iris.schemas.llm import ToolCall
from iris.schemas.memory import SessionState

MESSAGES = [
    Message("user", "Ricorda il codice è 4471", pinned=True),
    Message("assistant", "", tool_calls=[ToolCall("c1", "search_web", '{"query": "caffè"}')]),
    Message("tool", "[archived result arc-1]", tool_call_id="c1"),
    Message("assistant", "Fatto."),
]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "iris.sqlite3"


def test_same_messages_and_archive_after_a_restart(path):
    state = StateManager(Database(path))
    ref = state.archive("s1").save("riga\n" * 30 + "x" * 450 + "\nil codice", "tool_result")
    before = state.archive("s1").read(ref, 25, 20)
    state.save(SessionState("s1", MESSAGES))
    again = StateManager(Database(path))
    loaded = again.load("s1")
    assert loaded.messages == MESSAGES and loaded.session_id == "s1" and loaded.updated_at.tzinfo
    assert again.archive("s1").read(ref, 25, 20) == before and "il codice" in before
    assert again.archive("s1").size(ref) == state.archive("s1").size(ref)
    assert again.archive("s1").save("altro", "compacted") == "arc-2"


def test_never_saved(path):
    state = StateManager(Database(path))
    assert state.load("nuova") is None and state.read("nuova") is None and state.saved() == []
    with pytest.raises(KeyError):
        state.archive("nuova").read("arc-1")


def test_archive_not_saved_until_the_checkpoint_is(path):
    state = StateManager(Database(path))
    state.archive("s1").save("a", "tool_result")
    with pytest.raises(KeyError):
        StateManager(Database(path)).archive("s1").read("arc-1")


def test_saving_the_messages_alone_leaves_the_archive(path):
    state = StateManager(Database(path))
    state.archive("s1").save("a", "tool_result")
    state.save(SessionState("s1", MESSAGES))
    again = StateManager(Database(path))
    again.save(SessionState("s1", MESSAGES[:1]))
    last = StateManager(Database(path))
    assert last.archive("s1").read("arc-1") == "a" and last.load("s1").messages == MESSAGES[:1]


def test_two_owners_with_the_same_identifier(path):
    for owner in "AB":
        state = StateManager(Database(path)).for_user(owner)
        state.archive("cena").save(f"testo di {owner}", "tool_result")
        state.save(SessionState("cena", [Message("user", f"di {owner}")]))
    StateManager(Database(path), "A").save(SessionState("solo", []))
    for owner, names in (("A", {"solo", "cena"}), ("B", {"cena"}), ("C", set())):
        state = StateManager(Database(path)).for_user(owner)
        assert {s.session_id for s in state.saved()} == names
        if "cena" in names:
            assert state.load("cena").messages == [Message("user", f"di {owner}")]
            assert state.archive("cena").read("arc-1") == f"testo di {owner}"


def test_whole_checkpoint(path):
    archive = ContextArchive(700)
    archive.save("a\nb", "tool_result")
    state = StateManager(Database(path))
    at = state.write(Checkpoint(SessionState("s1", MESSAGES), archive, "Titolo", '[{"è": 1}]'))
    found = StateManager(Database(path)).read("s1", 700)
    assert found.state.updated_at == at
    assert (found.title, found.record, found.state.messages) == ("Titolo", '[{"è": 1}]', MESSAGES)
    assert found.archive.read("arc-1") == "a\nb" and found.archive.max_read_tokens == 700
    state.write(Checkpoint(SessionState("s1", MESSAGES[:1]), ContextArchive(), "Altro"), replacing=at)
    found = StateManager(Database(path)).read("s1")
    assert (found.title, found.record, len(found.state.messages)) == ("Altro", None, 1)
    with pytest.raises(KeyError):
        found.archive.read("arc-1")


def test_latest_first_and_at_most_as_many_as_asked(path):
    state = StateManager(Database(path))
    at = {}
    for name in ("a", "b", "c", "a"):
        at[name] = state.write(Checkpoint(SessionState(name, []), ContextArchive(), name.upper()), at.get(name))
    assert [(s.session_id, s.title) for s in state.saved(2)] == [("a", "A"), ("c", "C")]
    state.save(SessionState("b", []))
    assert [(s.session_id, s.title) for s in state.saved()] == [("b", "B"), ("a", "A"), ("c", "C")]


def test_a_save_that_fails_leaves_the_one_before(path):
    state = StateManager(Database(path))
    state.save(SessionState("s1", MESSAGES))
    other = sqlite3.connect(path)
    other.execute("CREATE TRIGGER full BEFORE INSERT ON archive BEGIN SELECT RAISE(ABORT, 'disk full'); END")
    other.commit()
    archive = ContextArchive()
    archive.save("a", "tool_result")
    with pytest.raises(DatabaseError):
        state.write(Checkpoint(SessionState("s1", []), archive, "x"), state.load("s1").updated_at)
    assert StateManager(Database(path)).load("s1").messages == MESSAGES


def test_readable_with_a_client(path):
    state = StateManager(Database(path), "anna")
    state.archive("s1").save("Perché no\nsì", "tool_result")
    state.save(SessionState("s1", MESSAGES))
    client = sqlite3.connect(path)
    [(owner, messages)] = client.execute("SELECT user_id, messages FROM sessions")
    assert owner == "anna" and "caffè" in messages and json.loads(messages)[0]["pinned"] is True
    assert client.execute("SELECT user_id, content FROM archive").fetchall() == [("anna", "Perché no\nsì")]


@pytest.mark.parametrize("name", ["", "  ", "a\nb", "x" * 81, "a\u200bb"])
def test_identifier_refused(path, name):
    with pytest.raises(ValueError):
        StateManager(Database(path)).save(SessionState(name, []))


def test_text_that_no_file_can_hold(path):
    state = StateManager(Database(path))
    state.archive("s1").save("a\ud800", "tool_result")
    state.save(SessionState("s1", [Message("user", "b\udfff")]))
    assert StateManager(Database(path)).load("s1").messages == [Message("user", "b\ufffd")]


@pytest.mark.parametrize("change", ["messages = '{'", "messages = '[{}]'", "updated_at = 'ieri'"])
def test_a_row_that_cannot_be_read(path, change):
    state = StateManager(Database(path))
    state.save(SessionState("s1", MESSAGES))
    other = sqlite3.connect(path)
    other.execute(f"UPDATE sessions SET {change}")
    other.commit()
    with pytest.raises(DatabaseError):
        state.load("s1")


def test_one_saved_meanwhile_is_not_replaced(path):
    mine, other = StateManager(Database(path)), StateManager(Database(path))
    checkpoint = Checkpoint(SessionState("s1", MESSAGES), ContextArchive(), "x")
    at = mine.write(checkpoint)
    later = other.write(checkpoint, at)
    for replacing in (at, None):
        with pytest.raises(Changed):
            mine.write(Checkpoint(SessionState("s1", []), ContextArchive(), "y"), replacing)
    assert mine.load("s1") == SessionState("s1", MESSAGES, later)
    with pytest.raises(Changed):
        mine.write(Checkpoint(SessionState("mai", []), ContextArchive(), "y"), at)
    assert mine.load("mai") is None
