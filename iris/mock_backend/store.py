"""In-memory mock store for notes, reminders, contacts and the Outbox.

The data is fictitious (see `seed.py`) and the clock is not the real one: it starts at
`seed.CLOCK_START` and moves one minute for every note added. The store never reads the
real time, files, network or environment, so the same calls always give the same results.
Its methods are what the tools of `iris/tools/` read and write.
"""

from datetime import datetime, timedelta
from typing import Literal

from iris.mock_backend import seed
from iris.schemas.domain import Contact, Message, Note, Reminder


class NotFoundError(LookupError):
    """The identifier names nothing in the store."""


def _next_number(items: list) -> int:
    return max((int(i.id.rsplit("-", 1)[1]) for i in items), default=0) + 1


def _check_query(query: str) -> str:
    folded = query.strip().casefold()
    if not folded:
        raise ValueError("the search text is blank")
    return folded


class Store:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._fill(seed.NOTES, seed.REMINDERS, seed.CONTACTS, [])

    def _fill(
        self,
        notes: list[Note],
        reminders: list[Reminder],
        contacts: list[Contact],
        messages: list[Message],
    ) -> None:
        self._notes = [n.model_copy(deep=True) for n in notes]
        self._reminders = [r.model_copy(deep=True) for r in reminders]
        self._contacts = [c.model_copy(deep=True) for c in contacts]
        self._messages = [m.model_copy(deep=True) for m in messages]
        self._next = {
            "note": _next_number(self._notes),
            "reminder": _next_number(self._reminders),
            "contact": _next_number(self._contacts),
            "message": _next_number(self._messages),
        }
        self._clock = max([seed.CLOCK_START, *(n.created_at for n in notes)])

    def _tick(self) -> datetime:
        return self._clock + timedelta(minutes=1)

    # notes

    def add_note(self, content: str, tags: list[str]) -> Note:
        now = self._tick()
        note = Note(
            id=f"note-{self._next['note']}", content=content, tags=tags, created_at=now
        ).model_copy(deep=True)
        self._next["note"] += 1
        self._clock = now
        self._notes.append(note)
        return note.model_copy(deep=True)

    def list_notes(self) -> list[Note]:
        ordered = sorted(self._notes, key=lambda n: n.created_at)
        return [n.model_copy(deep=True) for n in ordered]

    def search_notes(self, query: str) -> list[Note]:
        q = _check_query(query)
        return [
            n
            for n in self.list_notes()
            if q in n.content.casefold() or any(q in t.casefold() for t in n.tags)
        ]

    # reminders

    def add_reminder(self, text: str, due_at: datetime) -> Reminder:
        reminder = Reminder(
            id=f"reminder-{self._next['reminder']}", text=text, due_at=due_at, done=False
        )
        self._next["reminder"] += 1
        self._reminders.append(reminder)
        return reminder.model_copy(deep=True)

    def list_reminders(self) -> list[Reminder]:
        ordered = sorted(self._reminders, key=lambda r: r.due_at - seed.CLOCK_START)
        return [r.model_copy(deep=True) for r in ordered]

    def complete_reminder(self, reminder_id: str) -> Reminder:
        for i, r in enumerate(self._reminders):
            if r.id == reminder_id:
                done = r.model_copy(update={"done": True})
                self._reminders[i] = done
                return done.model_copy(deep=True)
        raise NotFoundError(f"no reminder with id {reminder_id!r}")

    # contacts

    def add_contact(
        self, name: str, channel: Literal["email", "telegram", "phone"], address: str
    ) -> Contact:
        contact = Contact(
            id=f"contact-{self._next['contact']}", name=name, channel=channel, address=address
        )
        self._next["contact"] += 1
        self._contacts.append(contact)
        return contact.model_copy(deep=True)

    def list_contacts(self) -> list[Contact]:
        ordered = sorted(self._contacts, key=lambda c: c.name.casefold())
        return [c.model_copy(deep=True) for c in ordered]

    def find_contacts(self, name: str) -> list[Contact]:
        q = _check_query(name)
        return [c for c in self.list_contacts() if q in c.name.casefold()]

    # outbox: messages are only recorded, never delivered

    def add_message(self, contact_id: str, text: str) -> Message:
        for c in self._contacts:
            if c.id == contact_id:
                message = Message(
                    id=f"message-{self._next['message']}",
                    name=c.name,
                    channel=c.channel,
                    address=c.address,
                    text=text,
                )
                self._next["message"] += 1
                self._messages.append(message)
                return message.model_copy(deep=True)
        raise NotFoundError(f"no contact with id {contact_id!r}")

    def list_messages(self) -> list[Message]:
        return [m.model_copy(deep=True) for m in self._messages]

    # whole state

    def snapshot(self) -> dict:
        return {
            "notes": [n.model_dump(mode="json") for n in self.list_notes()],
            "reminders": [r.model_dump(mode="json") for r in self.list_reminders()],
            "contacts": [c.model_dump(mode="json") for c in self.list_contacts()],
            "messages": [m.model_dump(mode="json") for m in self.list_messages()],
        }
