"""Records of the documents IRIS may search."""

import re
from dataclasses import dataclass, field
from datetime import date as Date

STRATEGIES = ("recursive", "fixed", "table")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def day(text: str) -> Date:
    """A date written as 2025-03-10; `ValueError` for any other form."""
    if not _DAY.fullmatch(text):
        raise ValueError("not a date like 2025-03-10")
    return Date.fromisoformat(text)


@dataclass(frozen=True)
class Chunk:
    """A Segment: a passage of a document, as it is written there."""

    id: str
    content: str
    source_ref: str
    position: int  # in the document, from 0
    score: float = 0.0  # cosine similarity with the question, when it was found by a search
    date: Date | None = None  # the one the document declares
    page: int | None = None  # of a PDF, from 1
    seen: bool = False  # transcribed from an image by the model


@dataclass(frozen=True)
class ChunkPolicy:
    """How a document is cut, in characters."""

    size: int = 800
    overlap: int = 100
    strategy: str = "recursive"

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("size must be at least 1")
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be 0 or more, and less than size")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    source_ref: str
    quoted: str


@dataclass(frozen=True)
class IngestReport:
    indexed_files: int = 0
    indexed_chunks: int = 0
    errors: dict[str, str] = field(default_factory=dict)
