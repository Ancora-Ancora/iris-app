"""Fictitious initial content of the mock store. Nothing here is real data."""

from datetime import datetime, timedelta, timezone

from iris.schemas.domain import Contact, Note, Reminder

_CET = timezone(timedelta(hours=1))

CLOCK_START = datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc)

NOTES = [
    Note(
        id="note-1",
        content="Gift ideas for Marta: a book or a plant",
        tags=["gifts", "marta"],
        created_at=datetime(2026, 1, 10, 9, 0, tzinfo=_CET),
    ),
    Note(
        id="note-2",
        content="Project meeting: agree on the delivery date",
        tags=["work"],
        created_at=datetime(2026, 1, 12, 15, 30, tzinfo=_CET),
    ),
]

REMINDERS = [
    Reminder(
        id="reminder-1",
        text="Call Marta",
        due_at=datetime(2026, 1, 20, 10, 0, tzinfo=_CET),
        done=False,
    ),
    Reminder(
        id="reminder-2",
        text="Pay the electricity bill",
        due_at=datetime(2026, 1, 18, 18, 0, tzinfo=_CET),
        done=False,
    ),
    Reminder(
        id="reminder-3",
        text="Send the report to Luca",
        due_at=datetime(2026, 1, 12, 12, 0, tzinfo=_CET),
        done=True,
    ),
]

CONTACTS = [
    Contact(id="contact-1", name="Marta Rossi", channel="telegram", address="@marta_rossi"),
    Contact(
        id="contact-2", name="Luca Bianchi", channel="email", address="luca.bianchi@example.com"
    ),
    Contact(id="contact-3", name="Studio Verdi", channel="phone", address="+39 02 555 0100"),
]
