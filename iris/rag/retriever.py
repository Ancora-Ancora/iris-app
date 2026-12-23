"""Search in the documents by meaning, and how well it finds the right ones."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from iris.config import DEFAULT_MIN_SCORE
from iris.rag.embeddings import Embeddings, embedding_name
from iris.rag.index import DocumentIndex, EmbeddingMismatch
from iris.schemas.knowledge import Chunk

__all__ = ["EmbeddingMismatch", "Retriever", "document_recall", "document_reciprocal_rank"]


class Retriever:
    def __init__(self, index: DocumentIndex, embeddings: Embeddings, min_score: float = DEFAULT_MIN_SCORE) -> None:
        if index.model != embedding_name(embeddings):
            raise EmbeddingMismatch(index.model, embedding_name(embeddings))
        self._index = index
        self._embeddings = embeddings
        self._min_score = min_score

    def search(self, query: str, k: int = 5, after: date | None = None) -> list[Chunk]:
        """At most `k` Segments, the most similar first, none below the threshold.

        With `after`, only of documents that declare that date or a later one.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if not len(self._index):
            return []
        found = self._index.nearest(self._embeddings.embed_query(query), k, after)
        return [c for c in found if c.score >= self._min_score]


def document_recall(found: Sequence[Chunk], expected: Sequence[str]) -> float:
    """The share of the expected documents among those found.

    A measure of documents, not of passages: a Segment of the right document counts also when it
    does not hold the answer.
    """
    wanted = set(expected)
    if not wanted:
        raise ValueError("no document is expected")
    return len(wanted & {c.source_ref for c in found}) / len(wanted)


def document_reciprocal_rank(found: Sequence[Chunk], expected: Sequence[str]) -> float:
    """One over the place of the first Segment of an expected document, 0 without any; its mean is the MRR.

    A measure of documents, as `document_recall`.
    """
    places = (place for place, c in enumerate(found, start=1) if c.source_ref in expected)
    return 1 / next(places, float("inf"))
