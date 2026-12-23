import json
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta, timezone

import pytest

from iris.harness.database import Database
from iris.mock_backend import store as in_memory
from iris.mock_backend.sqlite_store import SqliteStore
from iris.mock_backend.store import NotFoundError

UTC = timezone.utc
CET = timezone(timedelta(hours=1))


@pytest.fixture(params=["memory", "kept"], autouse=True)
def Store(request, monkeypatch):
    """Both stores follow the same rules; the kept one here with the clock of the other."""
    if request.param == "memory":
        kind = in_memory.Store
    else:
        def kind():
            return SqliteStore(Database(), "local", now=None)

    monkeypatch.setitem(globals(), "Store", kind)
    return kind


def test_initial_content():
    s = Store()
    notes = s.list_notes()
    assert [(n.id, n.content, n.tags, n.created_at) for n in notes] == [
        ("note-1", "Gift ideas for Marta: a book or a plant", ["gifts", "marta"],
         datetime(2026, 1, 10, 9, 0, tzinfo=CET)),
        ("note-2", "Project meeting: agree on the delivery date", ["work"],
         datetime(2026, 1, 12, 15, 30, tzinfo=CET)),
    ]
    rems = s.list_reminders()
    assert [(r.id, r.text, r.due_at, r.done) for r in rems] == [
        ("reminder-3", "Send the report to Luca", datetime(2026, 1, 12, 12, 0, tzinfo=CET), True),
        ("reminder-2", "Pay the electricity bill", datetime(2026, 1, 18, 18, 0, tzinfo=CET), False),
        ("reminder-1", "Call Marta", datetime(2026, 1, 20, 10, 0, tzinfo=CET), False),
    ]
    contacts = s.list_contacts()
    assert [(c.id, c.name, c.channel, c.address) for c in contacts] == [
        ("contact-2", "Luca Bianchi", "email", "luca.bianchi@example.com"),
        ("contact-1", "Marta Rossi", "telegram", "@marta_rossi"),
        ("contact-3", "Studio Verdi", "phone", "+39 02 555 0100"),
    ]


def test_new_note():
    s = Store()
    a = s.add_note("first", ["x"])
    b = s.add_note("second", [])
    assert (a.id, b.id) == ("note-3", "note-4")
    assert a.created_at == datetime(2026, 1, 15, 9, 1, tzinfo=UTC)
    assert b.created_at == datetime(2026, 1, 15, 9, 2, tzinfo=UTC)


def test_new_reminder():
    r = Store().add_reminder("Buy milk", datetime(2026, 2, 1, 8, 0, tzinfo=UTC))
    assert r.id == "reminder-4"
    assert r.done is False


def test_new_contact():
    c = Store().add_contact("Anna Neri", "email", "anna@example.com")
    assert c.id == "contact-4"


def _run(s):
    out = [
        s.add_note("n", ["t"]),
        s.add_reminder("r", datetime(2026, 3, 1, 8, 0, tzinfo=UTC)),
        s.add_contact("Zed", "phone", "123"),
        s.complete_reminder("reminder-1"),
        s.list_notes(),
        s.list_reminders(),
        s.list_contacts(),
        s.search_notes("marta"),
        s.find_contacts("a"),
    ]
    return out, s.snapshot()


def test_repeated_sequence():
    s = Store()
    first = _run(s)
    s.reset()
    assert _run(s) == first


def test_reset():
    s = Store()
    first = s.add_note("n", [])
    s.add_reminder("r", datetime(2026, 3, 1, tzinfo=UTC))
    s.add_contact("Zed", "phone", "1")
    s.complete_reminder("reminder-2")
    s.reset()
    assert s.snapshot() == Store().snapshot()
    assert s.add_note("n", []) == first


def test_invalid_element_changes_nothing():
    s = Store()
    before = s.snapshot()
    with pytest.raises(ValueError):
        s.add_note("  ", [])
    with pytest.raises(ValueError):
        s.add_note("ok", [" "])
    with pytest.raises(ValueError):
        s.add_note("ok", "work")
    with pytest.raises(ValueError):
        s.add_note("ok", None)
    with pytest.raises(ValueError):
        s.add_reminder("r", datetime(2026, 3, 1))
    with pytest.raises(ValueError):
        s.add_contact("Fax Guy", "fax", "1")
    assert s.snapshot() == before
    n = s.add_note("ok", [])
    assert n.id == "note-3"
    assert n.created_at == datetime(2026, 1, 15, 9, 1, tzinfo=UTC)
    assert s.add_reminder("r", datetime(2026, 3, 1, tzinfo=UTC)).id == "reminder-4"
    assert s.add_contact("Zed", "phone", "1").id == "contact-4"


def test_reminders_by_instant():
    s = Store()
    a = s.add_reminder("a", datetime(2026, 5, 1, 9, 30, tzinfo=UTC))
    b = s.add_reminder("b", datetime(2026, 5, 1, 11, 0, tzinfo=timezone(timedelta(hours=2))))
    ids = [r.id for r in s.list_reminders()]
    assert ids.index(b.id) < ids.index(a.id)
    assert "reminder-3" in ids


def test_reminders_by_instant_across_a_clock_change():
    rome = ZoneInfo("Europe/Rome")
    s = Store()
    later = s.add_reminder("later", datetime(2026, 10, 25, 2, 15, tzinfo=rome, fold=1))
    earlier = s.add_reminder("earlier", datetime(2026, 10, 25, 2, 30, tzinfo=rome, fold=0))
    ids = [r.id for r in s.list_reminders() if r.id in (later.id, earlier.id)]
    assert ids == [earlier.id, later.id]


def test_ties_keep_insertion_order():
    s = Store()
    due = datetime(2027, 1, 1, tzinfo=UTC)
    added = [s.add_reminder(f"r{i}", due).id for i in range(12)]
    assert [r.id for r in s.list_reminders() if r.due_at == due] == added
    assert added[6:8] == ["reminder-10", "reminder-11"]
    assert added[5] == "reminder-9"


def test_contacts_by_name():
    s = Store()
    s.add_contact("alberto", "email", "a@example.com")
    names = [c.name for c in s.list_contacts()]
    assert names.index("alberto") < names.index("Luca Bianchi")


def test_contacts_with_the_same_name_keep_insertion_order():
    s = Store()
    added = [s.add_contact("Anna", "phone", address).id for address in ("3", "1", "2")]
    added.append(s.add_contact("ANNA", "email", "0").id)
    assert [c.id for c in s.list_contacts()][:4] == added


def test_search_notes():
    s = Store()
    new = s.add_note("Buy flowers", ["marta"])
    assert [n.id for n in s.search_notes("MARTA")] == ["note-1", new.id]
    assert s.search_notes("zzz") == []


def test_search_notes_by_content_only():
    assert [n.id for n in Store().search_notes("DELIVERY")] == ["note-2"]


def test_find_contacts():
    assert [c.id for c in Store().find_contacts("ross")] == ["contact-1"]


def test_find_contacts_shared_name_fragment():
    s = Store()
    other = s.add_contact("Anna Rossi", "email", "anna@example.com")
    assert [c.id for c in s.find_contacts("ROSS")] == [other.id, "contact-1"]


def test_blank_search():
    s = Store()
    with pytest.raises(ValueError):
        s.search_notes("  ")
    with pytest.raises(ValueError):
        s.find_contacts("  ")


def test_complete_reminder():
    s = Store()
    assert s.complete_reminder("reminder-1").done is True
    assert s.complete_reminder("reminder-1").done is True
    assert {r.id: r.done for r in s.list_reminders()}["reminder-1"] is True


def test_unknown_reminder():
    s = Store()
    before = s.snapshot()
    with pytest.raises(NotFoundError, match="reminder-99"):
        s.complete_reminder("reminder-99")
    assert s.snapshot() == before
    assert issubclass(NotFoundError, LookupError)


def test_returned_values_are_copies():
    s = Store()
    tags = ["a"]
    added = s.add_note("n", tags)
    added.tags.append("x")
    tags.append("y")
    s.list_notes()[0].tags.append("z")
    s.search_notes("gift")[0].tags.append("w")
    snap = s.snapshot()
    snap["notes"][0]["tags"].append("q")
    snap["notes"].clear()
    assert s.list_notes()[0].tags == ["gifts", "marta"]
    assert s.list_notes()[2].tags == ["a"]
    assert len(s.snapshot()["notes"]) == 3


def test_snapshot():
    assert Store().snapshot() == Store().snapshot()
    snap = Store().snapshot()
    assert json.loads(json.dumps(snap)) == snap
    assert set(snap) == {"notes", "reminders", "contacts", "messages"}


def test_stores_are_separate():
    a, b = Store(), Store()
    a.add_note("n", [])
    assert len(b.list_notes()) == 2


def test_clock_moves_only_for_notes():
    s = Store()
    s.add_reminder("r", datetime(2026, 3, 1, tzinfo=UTC))
    s.add_contact("Zed", "phone", "1")
    n = s.add_note("n", [])
    assert n.id == "note-3"
    assert n.created_at == datetime(2026, 1, 15, 9, 1, tzinfo=UTC)


def test_outbox_starts_empty():
    s = Store()
    assert s.list_messages() == []
    assert s.snapshot()["messages"] == []


def test_add_message():
    s = Store()
    m = s.add_message("contact-1", "Arrivo alle 8")
    assert (m.id, m.name, m.channel, m.address, m.text) == (
        "message-1", "Marta Rossi", "telegram", "@marta_rossi", "Arrivo alle 8"
    )
    second = s.add_message("contact-1", "Ciao")
    assert [x.id for x in s.list_messages()] == ["message-1", "message-2"]
    assert s.list_messages()[1] == second
    assert s.snapshot()["messages"] == [x.model_dump(mode="json") for x in s.list_messages()]


def test_outbox_reset():
    s = Store()
    s.add_message("contact-1", "a")
    s.reset()
    assert s.list_messages() == []
    assert s.snapshot() == Store().snapshot()
    assert s.add_message("contact-1", "b").id == "message-1"


def test_invalid_message_changes_nothing():
    s = Store()
    before = s.snapshot()
    with pytest.raises(NotFoundError, match="contact-99"):
        s.add_message("contact-99", "hi")
    with pytest.raises(ValueError):
        s.add_message("contact-1", "  ")
    assert s.snapshot() == before
    assert s.add_message("contact-1", "ok").id == "message-1"


def test_message_lists_are_copies():
    s = Store()
    added = s.add_message("contact-1", "hi")
    assert added is not s.list_messages()[0]
    assert s.list_messages()[0] is not s.list_messages()[0]
    s.list_messages().clear()
    s.snapshot()["messages"].clear()
    assert len(s.list_messages()) == 1


def test_message_does_not_advance_the_clock():
    s = Store()
    s.add_message("contact-1", "hi")
    assert s.add_note("n", []).created_at == datetime(2026, 1, 15, 9, 1, tzinfo=UTC)
