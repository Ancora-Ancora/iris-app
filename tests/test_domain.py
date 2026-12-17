import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from iris.schemas.domain import AgentResponse, Contact, Message, Note, Reminder, parse_instant
from tests.examples import VALID

CLASSES = list(VALID)
FIELDS = [(cls, name) for cls in CLASSES for name in VALID[cls]]
DATE_FIELDS = {"created_at", "due_at"}


def load(cls, data):
    return cls.model_validate_json(json.dumps(data))


def error_fields(cls, data):
    with pytest.raises(ValidationError) as exc:
        load(cls, data)
    return {e["loc"][0] for e in exc.value.errors() if e["loc"]}, exc.value


@pytest.mark.parametrize("cls", CLASSES)
def test_valid_example_is_accepted(cls):
    data = VALID[cls]
    dumped = json.loads(load(cls, data).model_dump_json())
    for name, value in data.items():
        if name in DATE_FIELDS:
            assert datetime.fromisoformat(dumped[name]) == datetime.fromisoformat(value)
        else:
            assert dumped[name] == value


@pytest.mark.parametrize("cls,field", FIELDS)
def test_every_field_is_mandatory(cls, field):
    data = {k: v for k, v in VALID[cls].items() if k != field}
    assert field in error_fields(cls, data)[0]


@pytest.mark.parametrize("cls,field", FIELDS)
def test_null_is_refused(cls, field):
    assert field in error_fields(cls, {**VALID[cls], field: None})[0]


BLANK = [
    (Note, "content"), (Reminder, "text"), (Contact, "name"), (Contact, "address"),
    (AgentResponse, "message"), (Note, "id"), (Reminder, "id"), (Contact, "id"),
    (Message, "id"), (Message, "name"), (Message, "address"), (Message, "text"),
]


@pytest.mark.parametrize("cls,field", BLANK)
def test_blank_text_is_refused(cls, field):
    assert field in error_fields(cls, {**VALID[cls], field: "   "})[0]


@pytest.mark.parametrize("cls,field", [(Note, "tags"), (AgentResponse, "actions")])
def test_blank_list_element_is_refused(cls, field):
    assert field in error_fields(cls, {**VALID[cls], field: ["ok", "   "]})[0]


def test_empty_lists_are_accepted():
    assert load(Note, {**VALID[Note], "tags": []}).tags == []
    assert load(AgentResponse, {**VALID[AgentResponse], "actions": []}).actions == []


@pytest.mark.parametrize("channel", ["email", "telegram", "phone"])
def test_channels(channel):
    assert load(Contact, {**VALID[Contact], "channel": channel}).channel == channel


def test_unknown_channel_is_refused():
    fields, exc = error_fields(Contact, {**VALID[Contact], "channel": "fax"})
    assert "channel" in fields
    for allowed in ("email", "telegram", "phone"):
        assert allowed in str(exc)


def test_date_with_offset():
    expected = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
    assert load(Reminder, VALID[Reminder]).due_at == expected
    assert load(Reminder, {**VALID[Reminder], "due_at": "2026-12-16T09:00:00Z"}).due_at == expected


def test_date_without_offset():
    fields, exc = error_fields(Reminder, {**VALID[Reminder], "due_at": "2026-12-16T10:00:00"})
    assert "due_at" in fields
    assert "timezone" in str(exc)


@pytest.mark.parametrize("value", ["domani", "1765000000", 1765000000, ""])
def test_not_a_date(value):
    assert "due_at" in error_fields(Reminder, {**VALID[Reminder], "due_at": value})[0]


@pytest.mark.parametrize("value", [
    "2026-12-16x10:00:00+01:00",
    "2026-12-16 10:00:00+01:00",
    "2026-12-16T10:00:00+01:00:30",
    "2026-12-16",
])
def test_not_iso_8601(value):
    fields, exc = error_fields(Reminder, {**VALID[Reminder], "due_at": value})
    assert "due_at" in fields
    assert "not an ISO 8601 date and time" in str(exc)


@pytest.mark.parametrize("value", [
    "2026-12-16T10:00+01:00",
    "2026-12-16T10:00:00.000+01:00",
    "2026-12-16T09:00:00Z",
    "20261216T100000+0100",
    "2026-12-16T04:00:00-05:00",
])
def test_iso_8601_forms(value):
    expected = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
    assert load(Reminder, {**VALID[Reminder], "due_at": value}).due_at == expected


@pytest.mark.parametrize("cls", CLASSES)
def test_unknown_field_is_refused(cls):
    assert "extra" in error_fields(cls, {**VALID[cls], "extra": 1})[0]


@pytest.mark.parametrize("cls,field,value", [
    (AgentResponse, "needs_approval", "yes"),
    (Reminder, "done", 1),
])
def test_wrong_type_is_not_converted(cls, field, value):
    assert field in error_fields(cls, {**VALID[cls], field: value})[0]


@pytest.mark.parametrize("cls", CLASSES)
def test_values_are_frozen(cls):
    value = load(cls, VALID[cls])
    with pytest.raises(ValidationError):
        setattr(value, next(iter(VALID[cls])), "x")


@pytest.mark.parametrize("blank", ["\u200d", "\u3164"])
@pytest.mark.parametrize("cls,field", BLANK)
def test_text_that_shows_nothing_is_refused(cls, field, blank):
    assert field in error_fields(cls, {**VALID[cls], field: blank})[0]


@pytest.mark.parametrize("cls,field", BLANK)
@pytest.mark.parametrize("bad,code", [
    ("a\u200bb", "U+200B"), ("a\x00b", "U+0000"), ("\x1ca", "U+001C"),
    ("a\u202eb", "U+202E"), ("a\u2028b", "U+2028"),
])
def test_invisible_character_is_refused_with_its_code(cls, field, bad, code):
    fields, exc = error_fields(cls, {**VALID[cls], field: bad})
    assert field in fields and code in str(exc)


def test_invisible_character_in_list_element_is_refused():
    assert "tags" in error_fields(Note, {**VALID[Note], "tags": ["ok", "a\u200b"]})[0]


def test_line_feed_tab_and_joined_emoji_are_kept():
    text = "a\nb\tc 👨\u200d👩\u200d👧"
    assert load(Note, {**VALID[Note], "content": text}).content == text


def test_parse_instant_accepts_an_offset():
    assert parse_instant("2026-12-18T10:00:00+01:00") == datetime(
        2026, 12, 18, 9, 0, tzinfo=timezone.utc
    )


@pytest.mark.parametrize(
    "text,message",
    [("domani", "not an ISO 8601"), ("2026-12-18T10:00:00", "offset"),
     ("1765000000", "not an ISO 8601")],
)
def test_parse_instant_refuses(text, message):
    with pytest.raises(ValueError, match=message):
        parse_instant(text)
