"""The index of the documents, on disk: the only module that knows Chroma."""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from iris.schemas.knowledge import Chunk

_MARKER = "current.json"
_NAME = "documents"
_MAKE = "make it again with python -m iris.rag.ingest"


class IndexUnusable(Exception):
    """The index cannot be used; the message is safe to show to the person."""


class EmbeddingMismatch(IndexUnusable):
    """The index was built with another embedding model."""

    def __init__(self, built_with: str, asked: str) -> None:
        super().__init__(
            f"the documents were indexed with {built_with}, not with {asked}: "
            "index them again with python -m iris.rag.ingest"
        )


@dataclass(frozen=True)
class IndexedDocument:
    source_ref: str
    date: date | None
    segments: int


@dataclass(frozen=True)
class Marker:
    """Which subfolder holds the index, and since which write: `token` changes at each."""

    token: str
    folder: str
    model: str
    segments: int


def marker(folder: Path) -> Marker | None:
    """None when nothing was ever indexed; it does not import Chroma."""
    try:
        return Marker(**json.loads((folder / _MARKER).read_text(encoding="utf-8")))
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError, TypeError) as exc:
        raise IndexUnusable(f"the index of the documents cannot be read ({type(exc).__name__}): {_MAKE}") from exc


class DocumentIndex:
    """Segments with their vectors, all of one embedding model.

    It follows what other programs write. Reading never changes the disk. An index made `anew` is
    built aside, and takes the place of the one there only with `commit`.
    """

    def __init__(self, folder: Path, model: str, *, anew: bool = False) -> None:
        self.model = model
        self._folder = folder
        self._lock = threading.RLock()  # the page looks while a Run searches
        self._client: Any = None
        self._segments: Any = None  # None: nothing is indexed
        self._marker: Marker | None = None
        self._aside: str | None = None  # the subfolder being built
        if anew:
            with _told():
                self._begin()
        else:
            self._follow()

    def _follow(self) -> None:
        """Open what is on disk now, when it is not what is open."""
        if self._aside is not None or (now := marker(self._folder)) == self._marker:
            return
        self.close()
        if now is None or (now.model != self.model and not now.segments):
            return
        if now.model != self.model:
            raise EmbeddingMismatch(now.model, self.model)
        with _told():
            self._open(now.folder)
            self._segments.count()
        self._marker = now

    def _open(self, name: str, *, make: bool = False) -> None:
        import chromadb  # slow to import
        from chromadb.config import Settings

        # Chroma would otherwise send statistics of use to its makers.
        self._client = chromadb.PersistentClient(str(self._folder / name), Settings(anonymized_telemetry=False))
        if make:
            self._segments = self._client.create_collection(
                _NAME, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
            )
        else:
            self._segments = self._client.get_collection(_NAME, embedding_function=None)

    def _begin(self) -> None:
        self.close()
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        name = f"index-{uuid.uuid4().hex[:12]}"
        (self._folder / name).mkdir(mode=0o700)  # also where the folder itself is open to others
        self._aside = name
        self._open(name, make=True)

    def commit(self) -> None:
        """What was built aside becomes the index; the one before is deleted."""
        with self._lock, _told():
            if self._aside is None:
                return
            name, self._aside = self._aside, None
            self._mark(name)
            for path in self._folder.glob("index-*"):
                if path.name != name:
                    shutil.rmtree(path, ignore_errors=True)

    def discard(self) -> None:
        """Forget what was built aside."""
        with self._lock:
            if self._aside is not None:
                name, self._aside = self._aside, None
                self.close()
                shutil.rmtree(self._folder / name, ignore_errors=True)

    def _mark(self, name: str) -> None:
        now = Marker(uuid.uuid4().hex, name, self.model, self._segments.count())
        written = self._folder / f"{_MARKER}.{now.token}"
        descriptor = os.open(written, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with open(descriptor, "w", encoding="utf-8") as file:
            json.dump(asdict(now), file)
        written.replace(self._folder / _MARKER)
        self._marker = now

    def close(self) -> None:
        with self._lock:
            client, self._client, self._segments, self._marker = self._client, None, None, None
            if client is not None:
                client.close()

    def _reading[T](self, read: Callable[[Any], T], nothing: T) -> T:
        with self._lock:
            self._follow()
            if self._segments is None:
                return nothing
            before = self._marker
            try:
                with _told():
                    return read(self._segments)
            except IndexUnusable:
                self._follow()  # deleted while it was read: another took its place
                if self._segments is None or self._marker == before:
                    raise
                with _told():
                    return read(self._segments)

    @contextmanager
    def _writing(self) -> Iterator[Any]:
        with self._lock:
            self._follow()
            with _told():
                first = self._segments is None
                if first:
                    self._begin()
                yield self._segments
                if first:
                    self.commit()
                elif self._aside is None:
                    self._mark(self._marker.folder)

    def __len__(self) -> int:
        return self._reading(lambda segments: segments.count(), 0)

    def replace(self, source_ref: str, chunks: list[Chunk], vectors: list[list[float]], digest: str = "") -> None:
        """Make these the Segments of the document."""
        with self._writing() as segments:
            before = set(segments.get(where={"source": source_ref}, include=[])["ids"])
            size = _largest_batch(self._client)
            for start in range(0, len(chunks), size):
                part = chunks[start : start + size]
                segments.upsert(
                    ids=[c.id for c in part],
                    embeddings=vectors[start : start + size],
                    documents=[c.content for c in part],
                    metadatas=[
                        {"source": c.source_ref, "position": c.position, "digest": digest, "of": len(chunks)}
                        | ({} if c.date is None else {"date": _number(c.date)})
                        for c in part
                    ],
                )
            gone = sorted(before - {c.id for c in chunks})
            for start in range(0, len(gone), size):
                segments.delete(ids=gone[start : start + size])

    def remove(self, source_ref: str) -> None:
        if source_ref in self.digests():
            with self._writing() as segments:
                segments.delete(where={"source": source_ref})

    def digests(self) -> dict[str, tuple[str, int]]:
        """What each document was when it was indexed, "" if it was not written whole, and its number of Segments."""
        read = self._metadatas()
        counted = Counter((m["source"], m["digest"], m["of"]) for m in read)
        total = Counter(m["source"] for m in read)
        return {source: (digest if n == of == total[source] else "", n) for (source, digest, of), n in counted.items()}

    def documents(self) -> list[IndexedDocument]:
        counted = Counter((m["source"], m.get("date")) for m in self._metadatas())
        return [IndexedDocument(source, _date(day), n) for (source, day), n in sorted(counted.items(), key=lambda i: i[0][0])]

    def nearest(self, vector: list[float], k: int, after: date | None = None) -> list[Chunk]:
        """The `k` Segments most similar to the vector, the most similar first."""
        if k < 1:
            return []
        where = None if after is None else {"date": {"$gte": _number(after)}}
        found = self._reading(lambda segments: segments.query(query_embeddings=[vector], n_results=k, where=where), None)
        if found is None:
            return []
        rows = zip(found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0], strict=True)
        return [Chunk(i, text, m["source"], m["position"], 1 - d, _date(m.get("date"))) for i, text, m, d in rows]

    def _metadatas(self) -> list[dict]:
        return self._reading(lambda segments: segments.get(include=["metadatas"])["metadatas"], [])


def _largest_batch(client: Any) -> int:
    return client.get_max_batch_size()


@contextmanager
def _told() -> Iterator[None]:
    """An error of Chroma or of the disk as one of ours."""
    try:
        yield
    except IndexUnusable:
        raise
    except Exception as exc:
        raise IndexUnusable(f"the index of the documents cannot be used ({type(exc).__name__}): {_MAKE} --anew") from exc


def _number(day: date) -> int:
    """20250310: Chroma compares numbers, not dates."""
    return day.year * 10_000 + day.month * 100 + day.day


def _date(number: int | None) -> date | None:
    return None if number is None else date(number // 10_000, number // 100 % 100, number % 100)
