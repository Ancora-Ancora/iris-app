"""Contents that are not only text, and what is read of a document."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath
from typing import Any

IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp")
PDF_TYPE = "application/pdf"


@dataclass(frozen=True)
class MediaRef:
    """A file on this computer; `pages`, from 1, are the ones wanted of a PDF, None for all."""

    path: str
    mime_type: str
    pages: list[int] | None = None


class ExtractMode(StrEnum):
    TEXT = "text"
    VISUAL = "visual"
    AUTO = "auto"


@dataclass(frozen=True)
class ContentPart:
    """Of kind `text`, with the text; or `image`, with its name, type, width, height and
    `origin`, which tells the file it was, never its bytes."""

    kind: str
    payload: Any


Content = str | list[ContentPart]


@dataclass(frozen=True)
class PageText:
    number: int
    text: str


@dataclass(frozen=True)
class Cost:
    """What a Reading spent; `kept` when some page was read before, and cost nothing now."""

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    seconds: float = 0.0
    kept: bool = False


@dataclass(frozen=True)
class ExtractResult:
    content: str
    source_ref: str
    mode_used: ExtractMode
    cost_hint: Cost
    rule: str = ""  # why this Reading
    pages: tuple[PageText, ...] = ()


def image_label(name: str, how: str = "") -> str:
    """What comes before an image; `how` is for the model only, and `text_of` leaves it out."""
    return f"[image: {PurePath(name).name}{'; ' if how else ''}{how}]"


def text_of(content: Content) -> str:
    """The content as text only: each image is its name, once also when its label comes before it."""
    if isinstance(content, str):
        return content
    lines: list[str] = []
    labelled = False
    for part in content:
        if part.kind == "text":
            lines.append(part.payload)
            labelled = True
            continue
        label = image_label(part.payload["name"])
        if labelled and (lines[-1] == label or lines[-1].startswith(f"{label[:-1]}; ")):
            lines[-1] = label
        else:
            lines.append(label)
        labelled = False
    return "\n".join(lines)
