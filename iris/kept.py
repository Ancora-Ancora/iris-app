"""What the commands keep for the Owner across programs: store, memory, saved Conversations, Runs, choices."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass

from iris.config import DEFAULT_OWNER, Settings
from iris.effects import print_effects, print_files
from iris.exchange import Exchange, exchanges_as_text, title_of
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database, DatabaseError
from iris.harness.memory import MemoryStore
from iris.harness.problems import one_line
from iris.harness.state_manager import Checkpoint, StateManager
from iris.mock_backend.sqlite_store import SqliteStore
from iris.rag.embeddings import Embeddings, hurried_embeddings
from iris.runtime.telemetry import Telemetry
from iris.schemas.effect import FileChange
from iris.schemas.memory import SessionState

_LATEST = 10


class Choices:
    """What the Owner chose in the page, for the next time it starts; the other commands do not follow it."""

    def __init__(self, db: Database, user_id: str) -> None:
        self._db = db
        self._user_id = user_id

    def mode(self) -> str | None:
        """The name of the Mode last chosen, which may not be there any more."""
        with self._db.reading() as run:
            row = run.execute("SELECT mode FROM choices WHERE user_id = ?", (self._user_id,)).fetchone()
        return None if row is None else row[0]

    def choose(self, mode: str) -> None:
        with self._db.transaction() as run:
            run.execute("INSERT OR REPLACE INTO choices (user_id, mode) VALUES (?, ?)", (self._user_id, mode))


@dataclass(frozen=True)
class Kept:
    store: SqliteStore
    memory: MemoryStore
    states: StateManager
    runs: Telemetry
    choices: Choices

    def snapshot(self) -> dict:
        """Everything kept, for `print_effects`."""
        memories = [entry.model_dump(mode="json") for entry in reversed(self.memory.all())]
        return {**self.store.snapshot(), "memories": memories, "profile": self.memory.profile_lines()}


def kept_in(db: Database, user_id: str = DEFAULT_OWNER, embeddings: Embeddings | None = None) -> Kept:
    return Kept(
        SqliteStore(db, user_id),
        MemoryStore(db, user_id, embeddings),
        StateManager(db, user_id),
        Telemetry(db, user_id),
        Choices(db, user_id),
    )


def open_kept(settings: Settings) -> Kept:
    """The file and the Owner the settings name; `DatabaseError` when it cannot be used.

    With an OpenAI key the Memories are found by meaning.
    """
    embeddings = None if settings.embedding_key is None else hurried_embeddings(settings)
    return kept_in(Database(settings.db_path), settings.user, embeddings)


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


def print_kept_effects(kept: Kept, before: dict, files: Sequence[FileChange] = ()) -> None:
    try:
        after = kept.snapshot()
    except DatabaseError as error:
        print(f"iris: the effects are not known: {one_line(str(error))}", file=sys.stderr)
        print_files(files)  # known all the same: they were told as they were written
    else:
        print_effects(before, after, kept=True, files=files)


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
