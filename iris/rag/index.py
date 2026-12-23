"""The index of the documents, on disk: the only module that knows Chroma."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from iris.schemas.knowledge import Chunk

_FILE = "chroma.sqlite3"  # Chroma's own
_NAME = "documents"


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


def stamp(folder: Path) -> tuple:
    """It changes whenever the index does."""
    found = []
    for path in sorted(folder.glob(_FILE + "*")):  # with its journal, which comes and goes
        with suppress(FileNotFoundError):
            found.append((path.name, path.stat().st_mtime_ns, path.stat().st_size))
    return tuple(found)


def is_there(folder: Path) -> bool:
    """Whether something was ever indexed; it does not import Chroma."""
    return (folder / _FILE).is_file()


class DocumentIndex:
    """Segments with their vectors, all of one embedding model."""

    def __init__(self, folder: Path, model: str, *, anew: bool = False) -> None:
        """`anew` forgets an index of another model, instead of refusing it."""
        self.model = model
        import chromadb  # slow to import
        from chromadb.config import Settings

        try:
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            # Chroma would otherwise send statistics of use to its makers.
            client = self._client = chromadb.PersistentClient(str(folder), Settings(anonymized_telemetry=False))
            self._segments = self._open(client, model)
            built_with = self._segments.metadata["model"]
            if built_with != model:
                if self._segments.count() and not anew:
                    raise EmbeddingMismatch(built_with, model)
                client.delete_collection(_NAME)
                self._segments = self._open(client, model)
        except IndexUnusable:
            raise
        except Exception as exc:
            raise IndexUnusable(f"the index of the documents cannot be opened: {type(exc).__name__}") from exc

    @staticmethod
    def _open(client: Any, model: str) -> Any:
        return client.get_or_create_collection(
            _NAME, embedding_function=None, metadata={"model": model},
            configuration={"hnsw": {"space": "cosine"}},
        )

    def close(self) -> None:
        self._client.close()

    def __len__(self) -> int:
        with _told():
            return self._segments.count()

    def replace(self, source_ref: str, chunks: list[Chunk], vectors: list[list[float]], digest: str = "") -> None:
        """Make these the Segments of the document."""
        before = set(self._segments.get(where={"source": source_ref}, include=[])["ids"])
        self._segments.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.content for c in chunks],
            metadatas=[
                {"source": c.source_ref, "position": c.position, "digest": digest}
                | ({} if c.date is None else {"date": _number(c.date)})
                for c in chunks
            ],
        )
        if gone := sorted(before - {c.id for c in chunks}):
            self._segments.delete(ids=gone)

    def remove(self, source_ref: str) -> None:
        self._segments.delete(where={"source": source_ref})

    def digests(self) -> dict[str, tuple[str, int]]:
        """What each document was when it was indexed, and its number of Segments."""
        counted = Counter((m["source"], m["digest"]) for m in self._metadatas())
        return {source: (digest, n) for (source, digest), n in counted.items()}

    def documents(self) -> list[IndexedDocument]:
        counted = Counter((m["source"], m.get("date")) for m in self._metadatas())
        return [IndexedDocument(source, _date(day), n) for (source, day), n in sorted(counted.items(), key=lambda i: i[0][0])]

    def nearest(self, vector: list[float], k: int, after: date | None = None) -> list[Chunk]:
        """The `k` Segments most similar to the vector, the most similar first."""
        if k < 1 or not len(self):
            return []
        with _told():
            found = self._segments.query(
                query_embeddings=[vector], n_results=k,
                where=None if after is None else {"date": {"$gte": _number(after)}},
            )
        rows = zip(found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0], strict=True)
        return [Chunk(i, text, m["source"], m["position"], 1 - d, _date(m.get("date"))) for i, text, m, d in rows]

    def _metadatas(self) -> list[dict]:
        with _told():
            return self._segments.get(include=["metadatas"])["metadatas"]


@contextmanager
def _told() -> Iterator[None]:
    """An error of Chroma, e.g. on an index made again meanwhile with another model, as one of ours."""
    try:
        yield
    except Exception as exc:
        raise IndexUnusable(f"the index of the documents cannot be read: {type(exc).__name__}") from exc


def _number(day: date) -> int:
    """20250310: Chroma compares numbers, not dates."""
    return day.year * 10_000 + day.month * 100 + day.day


def _date(number: int | None) -> date | None:
    return None if number is None else date(number // 10_000, number // 100 % 100, number % 100)
