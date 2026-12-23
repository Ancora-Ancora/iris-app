"""The memory of IRIS: Memories, Recall and the Profile, each view bound to one Owner."""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import sys
import unicodedata
from array import array
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from iris.config import DEFAULT_OWNER
from iris.harness.database import Database
from iris.harness.problems import one_line
from iris.rag.embeddings import EmbeddingError, Embeddings, embedding_name
from iris.schemas.context import PROFILE_MARK
from iris.schemas.memory import MemoryEntry, UserProfile
from iris.schemas.text import is_blank, text_problem

MAX_ENTRIES = 60  # of the Profile: it is in every request and is never compacted
MAX_LENGTH = 200  # of each of its texts
MIN_SIMILARITY = 0.3  # of a Memory found by meaning; right for the default model

_PAIRS = ("preferences", "known_people")
_FACTS = "stable_facts"
_SHORT = 3

_log = logging.getLogger(__name__)


def _words(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text.casefold())
    return set(re.findall(r"[^\W_]+", "".join(c for c in plain if not unicodedata.combining(c))))


def _asked_words(query: str) -> set[str]:
    if is_blank(query):
        raise ValueError("the query is blank")
    words = _words(query)
    return {w for w in words if len(w) >= _SHORT} or words


def _unit(vector: Sequence[float]) -> list[float] | None:
    """The vector with length 1; None when it has no direction to compare."""
    try:
        length = math.hypot(*vector)
        return [x / length for x in vector] if 0 < length < math.inf else None
    except TypeError:
        return None


def _packed(vector: list[float]) -> bytes:
    """32-bit numbers, the least significant byte first on every computer."""
    numbers = array("f", vector)
    if sys.byteorder == "big":
        numbers.byteswap()
    return numbers.tobytes()


def _unpacked(data: bytes) -> array:
    numbers = array("f")
    numbers.frombytes(data)
    if sys.byteorder == "big":
        numbers.byteswap()
    return numbers


def _checked(text: Any) -> str:
    if not isinstance(text, str):
        raise ValueError("every entry of the profile must be a text")
    problem = text_problem(text)
    if problem is not None:
        raise ValueError(f"an entry of the profile {problem}")
    text = text.strip()
    if len(text) > MAX_LENGTH:
        raise ValueError(f"an entry of the profile is longer than {MAX_LENGTH} characters")
    return text


def _same(text: str, among: Any) -> str | None:
    """The one of `among` that differs at most by case, or None."""
    return next((known for known in among if known.casefold() == text.casefold()), None)


def _merged(profile: UserProfile, patch: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(str(key) for key in patch if key not in (*_PAIRS, _FACTS))
    if unknown:
        raise ValueError(f"the profile has no field {', '.join(unknown)}")
    if not any(patch.values()):
        raise ValueError(f"nothing to change: give {', '.join(_PAIRS)} or {_FACTS}")
    merged: dict[str, Any] = {}
    for field in _PAIRS:
        pairs, change = dict(getattr(profile, field)), patch.get(field) or {}
        if not isinstance(change, dict):
            raise ValueError(f"{field} must be names with a value")
        for name, value in change.items():
            name, value = _checked(name), _checked(value)
            pairs[_same(name, pairs) or name] = value
        merged[field] = pairs
    facts, new = list(profile.stable_facts), patch.get(_FACTS) or []
    if not isinstance(new, list):
        raise ValueError(f"{_FACTS} must be a list")
    for fact in map(_checked, new):
        if _same(fact, facts) is None:
            facts.append(fact)
    merged[_FACTS] = facts
    size = sum(len(part) for part in merged.values())
    if size > MAX_ENTRIES and size > sum(len(getattr(profile, field)) for field in merged):
        raise ValueError(f"the profile is full: at most {MAX_ENTRIES} entries")
    return merged


def _entry(row: tuple) -> MemoryEntry:
    ref, content, kind, source, created_at = row
    return MemoryEntry(
        id=ref, content=content, kind=kind, source=source, created_at=datetime.fromisoformat(created_at)
    )


class MemoryStore:
    """What is kept of one Owner. Failures of the file are `DatabaseError`, never silent.

    With `embeddings` a Memory is found by its meaning, else by its words. A failure of theirs
    never loses a Memory: that one is found by words.
    """

    def __init__(
        self, db: Database, user_id: str = DEFAULT_OWNER, embeddings: Embeddings | None = None
    ) -> None:
        if not isinstance(user_id, str) or is_blank(user_id):
            raise ValueError("the owner of a memory needs a name")
        self._db = db
        self._user_id = user_id
        self._embeddings = embeddings

    @property
    def user_id(self) -> str:
        return self._user_id

    def for_user(self, user_id: str) -> MemoryStore:
        """Another view on the same file; this one keeps its Owner. For the code that starts IRIS."""
        return MemoryStore(self._db, user_id, self._embeddings)

    # Memories

    def remember(self, entry: MemoryEntry) -> str:
        vector = self._vector(entry.content)  # before the transaction: the service may be slow
        with self._db.transaction() as run:
            run.execute(
                "INSERT INTO memories (id, user_id, kind, content, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entry.id, self._user_id, entry.kind, entry.content, entry.source,
                    entry.created_at.astimezone(timezone.utc).isoformat(),
                ),
            )  # fmt: skip
            if vector is not None:
                run.execute(
                    "INSERT INTO memory_vectors (memory_id, user_id, model, vector) VALUES (?, ?, ?, ?)",
                    (entry.id, self._user_id, embedding_name(self._embeddings), _packed(vector)),
                )
        return entry.id

    def recall(self, query: str, k: int = 5) -> list[MemoryEntry]:
        """At most `k` Memories that answer the query, the most relevant and recent first.

        One with a vector of the model in use is as relevant as its meaning is similar, and is left
        out below `MIN_SIMILARITY`; any other as the share of the words of the query it has.
        """
        if k < 1:
            raise ValueError("at least one memory must be asked")
        asked = _asked_words(query)
        if not asked:
            return []
        vectors = self._vectors()
        wanted = self._vector(query, asking=True) if vectors else None
        found = []
        for entry in self.all():
            vector = vectors.get(entry.id)
            alike = math.nan
            if wanted is not None and vector is not None and len(vector) == len(wanted):
                alike = math.sumprod(wanted, vector)
            if math.isfinite(alike):  # a damaged vector is as none
                relevance = min(alike, 1.0)
                enough = relevance >= MIN_SIMILARITY
            else:
                relevance = len(asked & _words(entry.content)) / len(asked) if asked else 0.0
                enough = relevance > 0
            if enough:
                found.append(entry.model_copy(update={"relevance": relevance}))
        found.sort(key=lambda e: (e.relevance, e.created_at), reverse=True)
        return found[:k]

    def _vector(self, text: str, asking: bool = False) -> list[float] | None:
        """The vector of a text, or None when it cannot be had."""
        if self._embeddings is None:
            return None
        try:
            found = self._embeddings.embed_query(text) if asking else self._embeddings.embed_documents([text])[0]
        except EmbeddingError as error:
            _log.info("found by words: %s", error)
            return None
        return _unit(found)

    def _vectors(self) -> dict[str, array]:
        """Those of the model in use, by Memory."""
        if self._embeddings is None:
            return {}
        with self._db.reading() as run:
            rows = run.execute(
                "SELECT memory_id, vector FROM memory_vectors WHERE user_id = ? AND model = ?",
                (self._user_id, embedding_name(self._embeddings)),
            ).fetchall()
        with self._db.decoding():
            return {ref: _unpacked(data) for ref, data in rows}

    def latest(self, limit: int) -> list[MemoryEntry]:
        return sorted(self.all(), key=lambda e: e.created_at, reverse=True)[:limit]

    def all(self) -> list[MemoryEntry]:
        """The Owner's, the last written first."""
        with self._db.reading() as run:
            rows = run.execute(
                "SELECT id, content, kind, source, created_at FROM memories WHERE user_id = ? ORDER BY rowid DESC",
                (self._user_id,),
            ).fetchall()
        with self._db.decoding():
            return [_entry(row) for row in rows]

    # the Profile

    def get_profile(self, user_id: str) -> UserProfile:
        self._check_owner(user_id)
        with self._db.reading() as run:
            return self._profile(run)

    def update_profile(self, user_id: str, patch: dict) -> UserProfile:
        """Add or replace what the patch names; `ValueError`, and nothing changed, when it is wrong."""
        self._check_owner(user_id)
        with self._db.transaction() as run:
            merged = _merged(self._profile(run), patch)
            now = datetime.now(timezone.utc).replace(microsecond=0)
            texts = (json.dumps(merged[field], ensure_ascii=False) for field in (*_PAIRS, _FACTS))
            run.execute(
                "INSERT OR REPLACE INTO profiles (user_id, preferences, known_people, stable_facts, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (self._user_id, *texts, now.isoformat()),
            )
        return UserProfile(user_id=self._user_id, **merged, updated_at=now)

    def profile_text(self) -> str | None:
        """The Profile as the model reads it; None when it is empty."""
        lines = self.profile_lines()
        return "\n".join([PROFILE_MARK, *lines]) if lines else None

    def profile_lines(self) -> list[str]:
        """The Profile, one entry a line."""
        profile = self.get_profile(self._user_id)
        lines = [f"preference: {name} = {value}" for name, value in profile.preferences.items()]
        lines += [f"person: {name} = {value}" for name, value in profile.known_people.items()]
        lines += [f"fact: {fact}" for fact in profile.stable_facts]
        return [one_line(line) for line in lines]

    def _check_owner(self, user_id: str) -> None:
        if user_id != self._user_id:
            raise PermissionError("this view of the memory belongs to another owner")

    def _profile(self, run: sqlite3.Connection) -> UserProfile:
        row = run.execute(
            "SELECT preferences, known_people, stable_facts, updated_at FROM profiles WHERE user_id = ?",
            (self._user_id,),
        ).fetchone()
        if row is None:
            return UserProfile(user_id=self._user_id)
        with self._db.decoding():
            preferences, people, facts = map(json.loads, row[:3])
            return UserProfile(
                user_id=self._user_id,
                preferences=preferences,
                known_people=people,
                stable_facts=facts,
                updated_at=datetime.fromisoformat(row[3]),
            )
