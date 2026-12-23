"""The one SQLite file that keeps what outlives a program (ADR-0010)."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_APPLICATION_ID = 0x49524953  # "IRIS", written in the file: it tells ours from any other
_WAIT_SECONDS = 5  # for another program that is writing

_TABLES = (
    "CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, kind TEXT NOT NULL, "
    "content TEXT NOT NULL, source TEXT NOT NULL, created_at TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS memories_of ON memories (user_id)",
    "CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, preferences TEXT NOT NULL, "
    "known_people TEXT NOT NULL, stable_facts TEXT NOT NULL, updated_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS records (user_id TEXT NOT NULL, kind TEXT NOT NULL, id TEXT NOT NULL, "
    "position INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY (user_id, kind, id))",
)


class DatabaseError(Exception):
    """The file cannot be opened, read or written; the text never holds what it keeps."""


class Database:
    """An open file, or a database in memory without one; usable from any thread."""

    def __init__(self, path: Path | None = None) -> None:
        self._name = "the memory" if path is None else str(path)
        self._lock = threading.RLock()
        try:
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                # Made here, so that it is never readable by others, not even at first.
                os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
            self._connection = sqlite3.connect(
                ":memory:" if path is None else path,
                timeout=_WAIT_SECONDS,
                isolation_level=None,  # transactions are opened by `transaction` only
                check_same_thread=False,
            )
        except (OSError, sqlite3.Error) as error:
            raise self._error(error) from None
        try:
            with self.transaction() as run:
                self._prepare(run)
        except DatabaseError:
            self.close()
            raise

    def _prepare(self, run: sqlite3.Connection) -> None:
        [application] = run.execute("PRAGMA application_id").fetchone()
        if application != _APPLICATION_ID:
            if application or run.execute("SELECT 1 FROM sqlite_master").fetchone():
                raise DatabaseError(f"{self._name} is not a memory of IRIS")
            run.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        for table in _TABLES:
            run.execute(table)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """All or nothing, and alone: no other thread or program writes in between."""
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                try:
                    yield self._connection
                    self._connection.execute("COMMIT")
                except BaseException:
                    if self._connection.in_transaction:
                        self._connection.execute("ROLLBACK")
                    raise
            except sqlite3.Error as error:
                raise self._error(error) from None

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _error(self, error: Exception) -> DatabaseError:
        reason = error.strerror if isinstance(error, OSError) else str(error)
        return DatabaseError(f"cannot use {self._name}: {reason or type(error).__name__}")
