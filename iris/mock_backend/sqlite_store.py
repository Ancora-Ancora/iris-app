"""The store of notes, reminders, contacts and sent messages, kept in a file for one Owner."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

from iris.harness.database import Database
from iris.harness.now import local_now
from iris.mock_backend.store import Store
from iris.schemas.domain import Contact, Message, Note, Reminder

_KINDS = {"note": Note, "reminder": Reminder, "contact": Contact, "message": Message}


class _Loaded(Store):
    """The store in memory with the content of the file, for the length of one operation."""

    def __init__(self, items: dict[str, list], now: Callable[[], datetime] | None) -> None:
        super().__init__()
        self._now = now
        if items:
            self._fill(items["note"], items["reminder"], items["contact"], items["message"])

    def _tick(self) -> datetime:
        return self._now() if self._now is not None else super()._tick()

    def rows(self) -> dict[tuple[str, str], tuple[int, str]]:
        """(position, JSON) of each item, by kind and identifier."""
        kinds = zip(_KINDS, (self._notes, self._reminders, self._contacts, self._messages))
        return {
            (kind, item.id): (position, json.dumps(item.model_dump(mode="json"), ensure_ascii=False))
            for kind, items in kinds
            for position, item in enumerate(items)
        }


class SqliteStore:
    """The operations, the rules and the initial content of `Store`, kept across programs.

    Each operation is one transaction on what the file holds then. Notes are dated with `now`; with
    None, with the clock of `Store`.
    """

    def __init__(
        self, db: Database, user_id: str, now: Callable[[], datetime] | None = local_now
    ) -> None:
        self._db = db
        self._user_id = user_id
        self._now = now

    def _run(self, operation: Callable[[_Loaded], Any]) -> Any:
        with self._db.transaction() as run:
            items = self._read(run)
            store = _Loaded(items, self._now)
            before = store.rows() if items else {}
            result = operation(store)
            changed = [(key, row) for key, row in store.rows().items() if before.pop(key, None) != row]
            run.executemany(
                "DELETE FROM store_items WHERE user_id = ? AND kind = ? AND id = ?",
                [(self._user_id, *key) for key in before],
            )
            run.executemany(
                "INSERT OR REPLACE INTO store_items (user_id, kind, id, position, data) VALUES (?, ?, ?, ?, ?)",
                [(self._user_id, *key, *row) for key, row in changed],
            )
        return result

    def _look(self, operation: Callable[[_Loaded], Any]) -> Any:
        """An operation that changes nothing: it neither writes nor waits for who writes."""
        with self._db.reading() as run:
            return operation(_Loaded(self._read(run), self._now))

    def _read(self, run: sqlite3.Connection) -> dict[str, list]:
        """The items by kind, in order of insertion; empty for an Owner with nothing yet."""
        rows = run.execute(
            "SELECT kind, data FROM store_items WHERE user_id = ? ORDER BY kind, position", (self._user_id,)
        ).fetchall()
        if not rows:
            return {}
        items: dict[str, list] = {kind: [] for kind in _KINDS}
        with self._db.decoding():
            for kind, data in rows:
                items[kind].append(_KINDS[kind].model_validate_json(data))
        return items

    def reset(self) -> None:
        self._run(lambda s: s.reset())

    def add_note(self, content: str, tags: list[str]) -> Note:
        return self._run(lambda s: s.add_note(content, tags))

    def list_notes(self) -> list[Note]:
        return self._look(lambda s: s.list_notes())

    def search_notes(self, query: str) -> list[Note]:
        return self._look(lambda s: s.search_notes(query))

    def add_reminder(self, text: str, due_at: datetime) -> Reminder:
        return self._run(lambda s: s.add_reminder(text, due_at))

    def list_reminders(self) -> list[Reminder]:
        return self._look(lambda s: s.list_reminders())

    def complete_reminder(self, reminder_id: str) -> Reminder:
        return self._run(lambda s: s.complete_reminder(reminder_id))

    def add_contact(
        self, name: str, channel: Literal["email", "telegram", "phone"], address: str
    ) -> Contact:
        return self._run(lambda s: s.add_contact(name, channel, address))

    def list_contacts(self) -> list[Contact]:
        return self._look(lambda s: s.list_contacts())

    def find_contacts(self, name: str) -> list[Contact]:
        return self._look(lambda s: s.find_contacts(name))

    def add_message(self, contact_id: str, text: str) -> Message:
        return self._run(lambda s: s.add_message(contact_id, text))

    def list_messages(self) -> list[Message]:
        return self._look(lambda s: s.list_messages())

    def snapshot(self) -> dict:
        return self._look(lambda s: s.snapshot())
