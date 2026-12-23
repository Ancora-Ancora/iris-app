"""Checkpoints: Conversations saved with their Archive, to be taken up again by any program."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from iris.config import DEFAULT_OWNER
from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database
from iris.schemas.context import Message
from iris.schemas.llm import ToolCall
from iris.schemas.memory import SessionState
from iris.schemas.text import is_blank, visible_only

MAX_NAME = 80
_SURROGATES = re.compile("[\ud800-\udfff]")  # no file can hold them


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
        """Save the messages, and the Archive when `archive` gave it; the title stays, if there is one."""
        self._write(state, self._archives.get(state.session_id))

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

    def write(self, checkpoint: Checkpoint) -> None:
        """Replace the whole Checkpoint, or leave the one before when it fails."""
        self._write(checkpoint.state, checkpoint.archive, checkpoint.title, checkpoint.record)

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

    def _write(
        self,
        state: SessionState,
        archive: ContextArchive | None,
        title: str | None = None,
        record: str | None = None,
    ) -> None:
        check_name(state.session_id)
        key = (self._user_id, state.session_id)
        messages = json.dumps([asdict(m) for m in state.messages], ensure_ascii=False)
        texts = [messages, title, record]
        messages, title, record = (None if t is None else _SURROGATES.sub("\ufffd", t) for t in texts)
        with self._db.transaction() as run:
            title = title or _title(run, key) or state.session_id
            # Deleted first: a new row comes after the others saved in the same instant.
            run.execute("DELETE FROM sessions WHERE user_id = ? AND session_id = ?", key)
            run.execute(
                "INSERT INTO sessions (user_id, session_id, messages, updated_at, title, record) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (*key, messages, datetime.now(timezone.utc).isoformat(), title, record),
            )
            if archive is None:
                return
            run.execute("DELETE FROM archive WHERE user_id = ? AND session_id = ?", key)
            run.executemany(
                "INSERT INTO archive (user_id, session_id, position, ref, content, tokens, split) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (*key, position, ref, _SURROGATES.sub("\ufffd", content), tokens, split)
                    for position, (ref, content, tokens, split) in enumerate(archive.entries())
                ],
            )


def _title(run: sqlite3.Connection, key: tuple[str, str]) -> str | None:
    row = run.execute("SELECT title FROM sessions WHERE user_id = ? AND session_id = ?", key).fetchone()
    return None if row is None else row[0]


def _messages(text: str) -> list[Message]:
    return [
        Message(**{**item, "tool_calls": [ToolCall(**call) for call in item["tool_calls"]]})
        for item in json.loads(text)
    ]
