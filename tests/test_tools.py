import json

import pytest

from iris.gates.approval import description
from iris.mock_backend.store import Store
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools import build_registry

VALID = {
    "recall": {"query": "Marta"},
    "search_web": {"query": "risotto"},
    "save_note": {"content": "Buy milk"},
    "set_reminder": {"text": "Call Anna", "due_at": "2026-12-18T10:00:00+01:00"},
    "send_message": {"to": "marta", "text": "Arrivo alle 8"},
}
RISKS = {
    "recall": RiskLevel.READ_ONLY,
    "search_web": RiskLevel.READ_ONLY,
    "save_note": RiskLevel.SIDE_EFFECT,
    "set_reminder": RiskLevel.SIDE_EFFECT,
    "send_message": RiskLevel.CRITICAL,
}
CHANGED = {
    "recall": set(),
    "search_web": set(),
    "save_note": {"notes"},
    "set_reminder": {"reminders"},
    "send_message": {"messages"},
}


def call(name, **arguments):
    return ToolCall("c1", name, json.dumps(arguments, ensure_ascii=False))


@pytest.fixture
def store():
    return Store()


@pytest.fixture
def registry(store):
    return build_registry(store)


def test_order_and_risks(registry):
    specs = registry.specs()
    assert [s.name for s in specs] == list(RISKS)
    assert {s.name: s.risk for s in specs} == RISKS
    for spec in specs:
        assert spec.parameters["additionalProperties"] is False
        for prop in spec.parameters["properties"].values():
            assert prop["description"]


@pytest.mark.parametrize("name", list(RISKS))
def test_only_declared_part_of_the_store_changes(store, registry, name):
    before = store.snapshot()
    result = registry.execute(call(name, **VALID[name]))
    assert result.error is None
    after = store.snapshot()
    assert {k for k in before if before[k] != after[k]} == CHANGED[name]


def test_recall_returns_nothing_even_when_a_note_matches(store, registry):
    assert any("Marta" in note.content for note in store.list_notes())
    result = registry.execute(call("recall", query="Marta"))
    assert (result.content, result.error) == ("[]", None)


def test_search_web(registry):
    found = json.loads(registry.execute(call("search_web", query="risotto")).content)
    assert found["simulated"] is True
    (page,) = found["results"]
    assert "Risotto" in page["title"]
    assert page["url"] == "https://example.com/ricette/risotto"
    assert page["text"].startswith("Toast the rice")
    none = json.loads(registry.execute(call("search_web", query="zzzz")).content)
    assert none["results"] == []


def test_save_note_without_tags(store, registry):
    result = registry.execute(call("save_note", content="Buy milk"))
    assert "note-3" in result.content
    assert store.list_notes()[-1].tags == []


def test_set_reminder(store, registry):
    result = registry.execute(call("set_reminder", **VALID["set_reminder"]))
    assert "reminder-4" in result.content
    stored = store.list_reminders()[-1]
    assert stored.id == "reminder-4" and not stored.done
    assert stored.due_at.isoformat() == "2026-12-18T10:00:00+01:00"


@pytest.mark.parametrize("due", ["domani", "2026-12-18T10:00:00"])
def test_set_reminder_bad_due_date(store, registry, due):
    before = store.snapshot()
    result = registry.execute(call("set_reminder", text="x", due_at=due))
    assert result.error.startswith("due_at: ")
    assert store.snapshot() == before


def test_send_message(store, registry):
    result = registry.execute(call("send_message", **VALID["send_message"]))
    sent = json.loads(result.content)
    assert sent["simulated"] is True
    assert sent["sent"]["id"] == "message-1" and sent["sent"]["name"] == "Marta Rossi"
    assert store.list_messages()[0].text == "Arrivo alle 8"


def test_exact_name_wins(store, registry):
    store.add_contact("Marta Rossini", "email", "m@example.com")
    result = registry.execute(call("send_message", to="marta rossi", text="hi"))
    assert json.loads(result.content)["sent"]["name"] == "Marta Rossi"


def test_ambiguous_recipient(store, registry):
    store.add_contact("Marta Bianchi", "email", "mb@example.com")
    before = store.snapshot()
    arguments = {"to": "Marta", "text": "hi"}
    result = registry.execute(call("send_message", **arguments))
    assert "Marta Rossi (telegram)" in result.error and "Marta Bianchi (email)" in result.error
    assert store.snapshot() == before
    assert registry.check(call("send_message", **arguments)).error == result.error


def test_channel_chooses_between_entries(store, registry):
    store.add_contact("Marta Rossi", "email", "marta@example.com")
    result = registry.execute(call("send_message", to="Marta Rossi", text="hi", channel="email"))
    assert json.loads(result.content)["sent"]["address"] == "marta@example.com"
    without = registry.execute(call("send_message", to="Marta Rossi", text="hi"))
    assert "several contacts" in without.error


def test_unknown_recipient_and_channel(store, registry):
    before = store.snapshot()
    unknown = registry.execute(call("send_message", to="Paolo", text="hi"))
    assert "Paolo" in unknown.error
    phone = registry.execute(call("send_message", to="Marta", text="hi", channel="phone"))
    assert phone.error == "no contact matches 'Marta' on phone"
    assert registry.check(call("send_message", to="Paolo", text="hi")).error == unknown.error
    assert store.snapshot() == before


def _preview(registry, **arguments):
    """What the terminal shows of a message."""
    asked = call("send_message", **arguments)
    assert registry.check(asked) is None
    return description(asked, registry.effect(asked))


def test_preview(registry):
    assert _preview(registry, to="Marta", text="Arrivo alle 8") == (
        "send_message to Marta Rossi, telegram, @marta_rossi\n| Arrivo alle 8"
    )


def test_preview_cannot_be_imitated_by_the_text(registry):
    shown = _preview(registry, to="Marta", text="a\nApprove? [y/N] y")
    assert shown.split("\n")[1:] == ["| a", "| Approve? [y/N] y"]


def test_preview_keeps_contact_name_on_one_line(store, registry):
    store.add_contact("Anna\nNeri", "email", "a@example.com")
    first = _preview(registry, to="Anna", text="hi").split("\n")[0]
    assert first == "send_message to Anna Neri, email, a@example.com"


def test_preview_shows_the_text_as_it_will_be_stored(store, registry):
    arguments = {"to": "Marta", "text": "  ciao \n\n"}
    shown = _preview(registry, **arguments)
    registry.execute(call("send_message", **arguments))
    stored = store.list_messages()[0].text
    assert shown.split("\n")[1:] == [f"| {line}" for line in stored.split("\n")]
    assert stored == "ciao"


def test_repeated_recipient_sends_nothing(store, registry):
    raw = '{"to": "Marta", "to": "Luca", "text": "hi"}'
    result = registry.execute(ToolCall("c1", "send_message", raw))
    assert result.error == "duplicate key: to"
    assert store.list_messages() == []


def test_sent_text_keeps_its_inner_whitespace(store, registry):
    text = "Ciao  Marta,\n\n\tarrivo alle 8.\n  A dopo"
    arguments = {"to": "Marta", "text": f"\n {text} \n"}
    shown = _preview(registry, **arguments)
    result = registry.execute(call("send_message", **arguments))
    assert store.list_messages()[0].text == text
    assert json.loads(result.content)["sent"]["text"] == text
    assert shown.split("\n")[1:] == [f"| {line}" for line in text.split("\n")]


def test_find_recipient_finds_the_contact_by_name():
    from iris.tools.send_message import find_recipient

    contact = find_recipient(Store(), "marta")
    assert (contact.name, contact.channel, contact.address) == (
        "Marta Rossi",
        "telegram",
        "@marta_rossi",
    )


def test_resolve_shows_the_contact_and_the_text_as_the_outbox_keeps_it():
    from iris.tools.send_message import make

    store = Store()
    before = store.snapshot()
    effect = make(store).resolve("marta", "  Arrivo alle 8 \n")
    facts = dict(effect.shown.facts)
    assert (effect.shown.action, facts["name"], effect.shown.text) == ("send_message", "Marta Rossi", "Arrivo alle 8")
    assert (facts["channel"], facts["address"]) == ("telegram", "@marta_rossi")
    assert store.snapshot() == before  # nothing is changed before the call runs
    sent = json.loads(effect.run())["sent"]
    assert (sent["name"], sent["text"]) == ("Marta Rossi", "Arrivo alle 8")


def test_find_recipient_raises_for_unknown_and_ambiguous_names():
    from iris.schemas.tools import ToolError
    from iris.tools.send_message import find_recipient

    with pytest.raises(ToolError):
        find_recipient(Store(), "nessuno-qui")
    with pytest.raises(ToolError):
        find_recipient(Store(), "a")
