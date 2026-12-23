"""The documents as the commands see them: searched when they can be, and told in any case."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from iris.config import ConfigError, Settings
from iris.rag.embeddings import Embeddings, embedding_name, embeddings_from_config
from iris.rag.index import DocumentIndex, IndexedDocument, IndexUnusable, marker
from iris.rag.retriever import Retriever


@dataclass(frozen=True)
class Indexed:
    """The index as it is now."""

    documents: tuple[IndexedDocument, ...] = ()
    retriever: Retriever | None = None  # None: there is nothing to search, or it cannot be searched
    problem: Exception | None = None  # `IndexUnusable`, or `ConfigError` without a key


class Documents:
    """The index the settings name. It may be made, or made again, while the program runs."""

    def __init__(self, settings: Settings, embeddings: Embeddings | None = None) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._index: DocumentIndex | None = None
        self._lock = threading.Lock()
        self._read: tuple[object, Indexed] | None = None

    def now(self) -> Indexed:
        """What is indexed; read again only when the index on disk changed."""
        with self._lock:
            try:
                at = marker(self._settings.index_path)
                if at is None:
                    return Indexed()
                if self._read is None or self._read[0] != at:
                    self._read = (at, self._look())
                return self._read[1]
            except IndexUnusable as error:
                return Indexed(problem=error)

    def close(self) -> None:
        with self._lock:
            if self._index is not None:
                self._index.close()
                self._index = self._read = None

    def _look(self) -> Indexed:
        given = self._embeddings
        if self._index is None:
            model = self._settings.embedding_model if given is None else embedding_name(given)
            self._index = DocumentIndex(self._settings.index_path, model)
        documents = tuple(self._index.documents())
        if not documents:
            return Indexed()
        try:
            if self._embeddings is None:
                self._embeddings = embeddings_from_config(self._settings)
            return Indexed(documents, Retriever(self._index, self._embeddings, self._settings.retrieval_min_score))
        except ConfigError as error:
            return Indexed(documents, problem=error)
