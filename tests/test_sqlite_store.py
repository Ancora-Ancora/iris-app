import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from iris.harness.database import Database
from iris.mock_backend.sqlite_store import SqliteStore
from iris.mock_backend.store import NotFoundError, Store

DUE = datetime(2027, 2, 1, 9, 0, tzinfo=timezone(timedelta(hours=1)))


def fill(store):
    store.add_note("è una nota", ["casa"])
    store.complete_reminder("reminder-1")
    store.add_reminder("Passaporto", DUE)
    store.add_contact("Anna Neri", "email", "anna@example.com")
    store.add_message("contact-4", "Ciao")


def test_content_survives_the_program(tmp_path):
    db = Database(tmp_path / "i.sqlite3")
    fill(store := SqliteStore(db, "local"))
    kept = store.snapshot()
    db.close()
    again = SqliteStore(Database(tmp_path / "i.sqlite3"), "local")
    assert again.snapshot() == kept
    assert again.add_note("altra", []).id == "note-4"
    assert again.list_messages()[0].name == "Anna Neri"


def test_owners_are_apart():
    db = Database()
    a, b = SqliteStore(db, "a"), SqliteStore(db, "b")
    fill(a)
    assert b.snapshot() == Store().snapshot()


def test_two_programs_on_one_store(tmp_path):
    a, b = (SqliteStore(Database(tmp_path / "i.sqlite3"), "local") for _ in range(2))
    a.add_note("uno", [])
    assert b.add_note("due", []).id == "note-4"
    assert [n.content for n in a.list_notes()][-2:] == ["uno", "due"]


def test_notes_are_dated_with_the_real_clock():
    note = SqliteStore(Database(), "local").add_note("a", [])
    assert abs(datetime.now(timezone.utc) - note.created_at) < timedelta(minutes=1)


def test_refused_operation_leaves_the_file_unchanged(tmp_path):
    store = SqliteStore(Database(tmp_path / "i.sqlite3"), "local")
    before = store.snapshot()
    with pytest.raises(ValueError):
        store.add_note(" ", [])
    with pytest.raises(NotFoundError):
        store.complete_reminder("reminder-9")
    assert store.snapshot() == before
    assert store.add_note("a", []).id == "note-3"


def test_records_are_readable_with_a_client(tmp_path):
    fill(SqliteStore(Database(tmp_path / "i.sqlite3"), "local"))
    rows = sqlite3.connect(tmp_path / "i.sqlite3").execute(
        "SELECT user_id, data FROM records WHERE kind = 'note' AND id = 'note-3'"
    )
    [(owner, data)] = rows.fetchall()
    assert owner == "local" and "è una nota" in data
