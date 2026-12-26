"""Checkpoints: Conversations saved with their Archive, to be taken up again by any program."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

from iris.config import DEFAULT_OWNER
from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database
from iris.schemas.context import Message
from iris.schemas.llm import ToolCall
from iris.schemas.media import Content, ContentPart
from iris.schemas.memory import SessionState
from iris.schemas.text import is_blank, visible_only, writable

MAX_NAME = 80


@dataclass(frozen=True)
class Checkpoint:
    """All that is saved of a Conversation; `record` is what the person saw, as its writer put it."""

    state: SessionState
    archive: ContextArchive
    title: str
    record: str | None = None


@dataclass(frozen=True)
class Saved:
    """One line of the list of what is saved."""

    session_id: str
    title: str
    updated_at: datetime


class Changed(Exception):
    """The Checkpoint in the file is not the one to replace: another program wrote or removed it."""


def check_name(session_id: str) -> None:
    """Raise `ValueError` for an identifier that a person could not read back or write again."""
    if is_blank(session_id) or len(session_id) > MAX_NAME:
        raise ValueError(f"the name of a conversation has from 1 to {MAX_NAME} characters")
    if "\n" in session_id or visible_only(session_id) != session_id:
        raise ValueError("the name of a conversation is one line of visible characters")


class StateManager:
    """The Checkpoints of one Owner; `for_user` gives the view of another."""

    def __init__(self, db: Database, user_id: str = DEFAULT_OWNER) -> None:
        self._db = db
        self._user_id = user_id
        self._archives: dict[str, ContextArchive] = {}  # those given by `archive`

    def for_user(self, user_id: str) -> StateManager:
        return StateManager(self._db, user_id)

    def load(self, session_id: str) -> SessionState | None:
        found = self.read(session_id)
        return None if found is None else found.state

    def save(self, state: SessionState) -> None:
        """Save the messages, and the Archive when `archive` gave it; the title and the record stay."""
        check_name(state.session_id)
        with self._db.transaction() as run:
            before = self._row(run, state.session_id)
            _, title, record = before or (None, state.session_id, None)
            self._write(run, state, self._archives.get(state.session_id), title, record, before)

    def archive(self, session_id: str) -> ContextArchive:
        """The Archive that `save` saves with that Conversation: as last saved, or empty."""
        if session_id not in self._archives:
            found = self.read(session_id)
            self._archives[session_id] = ContextArchive() if found is None else found.archive
        return self._archives[session_id]

    def read(self, session_id: str, max_read_tokens: int = 2_000) -> Checkpoint | None:
        key = (self._user_id, session_id)
        with self._db.reading() as run:
            row = run.execute(
                "SELECT messages, updated_at, title, record FROM sessions WHERE user_id = ? AND session_id = ?",
                key,
            ).fetchone()
            entries = run.execute(
                "SELECT ref, content, tokens, split FROM archive "
                "WHERE user_id = ? AND session_id = ? ORDER BY position",
                key,
            ).fetchall()
        if row is None:
            return None
        messages, updated_at, title, record = row
        with self._db.decoding():
            state = SessionState(session_id, _messages(messages), datetime.fromisoformat(updated_at))
        return Checkpoint(state, ContextArchive.restored(entries, max_read_tokens), title, record)

    def write(self, checkpoint: Checkpoint, replacing: datetime | None = None) -> datetime:
        """Replace the whole Checkpoint saved at `replacing`, None for a new one; when it is saved now.

        Raises `Changed` when the file holds another one: nothing is written then, nor on a failure.
        """
        state = checkpoint.state
        check_name(state.session_id)
        with self._db.transaction() as run:
            before = self._row(run, state.session_id)
            if (None if before is None else before[0]) != (None if replacing is None else replacing.isoformat()):
                raise Changed
            return self._write(run, state, checkpoint.archive, checkpoint.title, checkpoint.record, before)

    def saved(self, limit: int = 50) -> list[Saved]:
        """The latest saved first."""
        with self._db.reading() as run:
            rows = run.execute(
                "SELECT session_id, title, updated_at FROM sessions WHERE user_id = ? "
                "ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (self._user_id, limit),
            ).fetchall()
        with self._db.decoding():
            return [Saved(name, title, datetime.fromisoformat(at)) for name, title, at in rows]

    def _row(self, run: sqlite3.Connection, session_id: str) -> tuple[str, str, str | None] | None:
        """When it was saved, its title and its record."""
        return run.execute(
            "SELECT updated_at, title, record FROM sessions WHERE user_id = ? AND session_id = ?",
            (self._user_id, session_id),
        ).fetchone()

    def _write(
        self,
        run: sqlite3.Connection,
        state: SessionState,
        archive: ContextArchive | None,
        title: str,
        record: str | None,
        before: tuple[str, str, str | None] | None,
    ) -> datetime:
        key = (self._user_id, state.session_id)
        now = datetime.now(timezone.utc)
        if before is not None:  # never the same instant twice: it tells one Checkpoint from the next
            with self._db.decoding():
                now = max(now, datetime.fromisoformat(before[0]) + timedelta(microseconds=1))
        messages = json.dumps([asdict(m) for m in state.messages], ensure_ascii=False)
        # Deleted first: a new row comes after the others saved in the same instant.
        run.execute("DELETE FROM sessions WHERE user_id = ? AND session_id = ?", key)
        run.execute(
            "INSERT INTO sessions (user_id, session_id, messages, updated_at, title, record) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                *key,
                writable(messages),
                now.isoformat(),
                writable(title),
                None if record is None else writable(record),
            ),
        )
        if archive is not None:
            run.execute("DELETE FROM archive WHERE user_id = ? AND session_id = ?", key)
            run.executemany(
                "INSERT INTO archive (user_id, session_id, position, ref, content, tokens, split) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (*key, position, ref, writable(content), tokens, split)
                    for position, (ref, content, tokens, split) in enumerate(archive.entries())
                ],
            )
        return now


def _messages(text: str) -> list[Message]:
    return [
        Message(
            **{
                **item,
                "content": _content(item["content"]),
                "tool_calls": [ToolCall(**call) for call in item["tool_calls"]],
            }
        )
        for item in json.loads(text)
    ]


def _content(saved: str | list[dict]) -> Content:
    return saved if isinstance(saved, str) else [ContentPart(**part) for part in saved]
