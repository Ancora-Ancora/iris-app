"""What the commands keep for the Owner across programs: the store, the memory, the saved Conversations."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass

from iris.config import Settings
from iris.effects import print_effects
from iris.exchange import Exchange, exchanges_as_text, title_of
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database, DatabaseError
from iris.harness.memory import MemoryStore
from iris.harness.problems import one_line
from iris.harness.state_manager import Checkpoint, StateManager
from iris.mock_backend.sqlite_store import SqliteStore
from iris.schemas.memory import SessionState

_LATEST = 10


@dataclass(frozen=True)
class Kept:
    store: SqliteStore
    memory: MemoryStore
    states: StateManager

    def snapshot(self) -> dict:
        """Everything kept, for `print_effects`."""
        memories = [entry.model_dump(mode="json") for entry in reversed(self.memory.all())]
        return {**self.store.snapshot(), "memories": memories, "profile": self.memory.profile_lines()}


def open_kept(settings: Settings) -> Kept:
    """The file and the Owner the settings name; `DatabaseError` when it cannot be used."""
    db = Database(settings.db_path)
    return Kept(SqliteStore(db, settings.user), MemoryStore(db, settings.user), StateManager(db, settings.user))


def checkpoint(
    session_id: str,
    context: ContextManager,
    archive: ContextArchive,
    title: str | None,
    exchanges: Sequence[Exchange],
) -> Checkpoint:
    """The Conversation as it is now, to be saved; without a title it takes that of its first request."""
    return Checkpoint(
        SessionState(session_id, context.conversation()),
        archive,
        title or title_of(exchanges),
        exchanges_as_text(exchanges),
    )


def print_kept_effects(kept: Kept, before: dict) -> None:
    try:
        after = kept.snapshot()
    except DatabaseError as error:
        print(f"iris: the effects are not known: {one_line(str(error))}", file=sys.stderr)
    else:
        print_effects(before, after, kept=True)


def memory_lines(memory: MemoryStore) -> list[str]:
    """The Profile and the latest Memories, one a line; a failure is one line too."""
    try:
        lines = memory.profile_lines()
        latest = memory.latest(_LATEST)
    except DatabaseError as error:
        return [f"iris: {one_line(str(error))}"]
    lines += [
        one_line(f"{e.created_at.astimezone():%Y-%m-%d %H:%M} {e.kind}: {e.content}") for e in latest
    ]
    return lines or ["the memory is empty"]
