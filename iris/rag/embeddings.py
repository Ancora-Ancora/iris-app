"""The seam between the documents and whoever turns a text into a vector."""

from __future__ import annotations

from typing import Protocol

from iris.config import Settings


class EmbeddingError(Exception):
    """The vectors could not be had; the message is safe to show to the person."""


class Embeddings(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def embedding_name(embeddings: Embeddings) -> str:
    """The stable name of its model: vectors of different names are never compared."""
    return getattr(embeddings, "name", None) or type(embeddings).__name__


def embeddings_from_config(config: Settings, *, hurry: bool = False) -> Embeddings:
    """The real ones. In a `hurry` a failure comes soon: for who can do without."""
    from iris.providers.openai_embeddings import OpenAIEmbeddings  # the SDK is slow to import

    return OpenAIEmbeddings(config, hurry=hurry)
