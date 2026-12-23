"""Simulated embeddings for tests, demos and evaluation cases: no key, no network."""

from __future__ import annotations

import re
import zlib
from collections.abc import Mapping

from iris.rag.embeddings import EmbeddingError

_SIZE = 512


class WordEmbeddings:
    """Vectors by the words of a text, the same at every run; `alike` makes two words mean the same."""

    def __init__(self, alike: Mapping[str, str] | None = None, fails: bool = False) -> None:
        self.name = "words"
        self.fails = fails
        self.asked: list[list[str]] = []
        self._alike = alike or {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fails:
            raise EmbeddingError("the embeddings could not be had: simulated")
        self.asked.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * _SIZE
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(self._alike.get(word, word).encode()) % _SIZE] += 1
        return vector if any(vector) else [1.0, *vector[1:]]
