"""Embeddings asked of OpenAI, whatever the Provider of the model is."""

from __future__ import annotations

from typing import Any

import openai

from iris.config import ConfigError, Settings
from iris.rag.embeddings import EmbeddingError

_BATCH = 100  # texts in one request


class OpenAIEmbeddings:
    def __init__(self, settings: Settings, client: Any | None = None, *, hurry: bool = False) -> None:
        self.name = settings.embedding_model
        if client is None:
            if settings.embedding_key is None:
                raise ConfigError("OPENAI_API_KEY is not set: the documents are searched with embeddings of OpenAI")
            patience = {"max_retries": 0, "timeout": 10} if hurry else {"max_retries": 2, "timeout": 60}
            client = openai.OpenAI(api_key=settings.embedding_key, **patience)
        self._client = client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH):
            vectors += self._embed(texts[start : start + _BATCH])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            answer = self._client.embeddings.create(model=self.name, input=texts, encoding_format="float")
            vectors = [item.embedding for item in sorted(answer.data, key=lambda item: item.index)]
            readable = all(vector and all(isinstance(x, (int, float)) for x in vector) for vector in vectors)
        except (openai.OpenAIError, AttributeError, TypeError, ValueError) as exc:  # the SDK does not check the form
            raise EmbeddingError(f"the embeddings could not be had: {type(exc).__name__}") from exc
        if not readable:
            raise EmbeddingError("the embeddings could not be had: some are not vectors")
        if len(vectors) != len(texts):
            raise EmbeddingError("the embeddings could not be had: some are missing")
        return vectors
