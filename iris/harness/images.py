"""Images as they leave this computer: upright, not larger than needed, without hidden data."""

from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageOps

from iris.schemas.media import PDF_TYPE

LONGEST = 2048  # pixels on a side
_JPEG_QUALITY = 88
_HEAVIEST_PNG = 3_500_000  # bytes: a third more once written in a request


class BadImage(Exception):
    """The file is not an image that can be read; the message may be shown."""


@dataclass(frozen=True)
class Prepared:
    data: bytes
    mime_type: str
    width: int
    height: int
    origin: str = ""  # tells the file it was made from


def kind_of(data: bytes) -> str | None:
    """The type a file has by its first bytes, among those IRIS reads; the name says nothing."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"%PDF-"):
        return PDF_TYPE
    return None


def prepare(data: bytes, longest: int = LONGEST) -> Prepared:
    """The copy to send, at most `longest` pixels a side; the same bytes give the same copy."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as picture:
                kind = picture.format
                picture.load()
                copy = ImageOps.exif_transpose(picture)
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise BadImage("the image is too large") from None
    except Exception:  # each format has errors of its own
        raise BadImage("the image is damaged or cannot be read") from None
    copy = _ordinary(copy)
    copy.thumbnail((longest, longest), Image.Resampling.LANCZOS)
    clean = Image.new(copy.mode, copy.size)  # nothing of the original but its pixels
    clean.paste(copy)
    return replace(encoded(clean, kind), origin=hashlib.sha256(data).hexdigest())


def encoded(picture: Image.Image, kind: str | None) -> Prepared:
    """A PNG when it was one or has transparency, else a JPEG; a PNG too heavy for a vendor is a JPEG too."""
    if kind == "PNG" or picture.mode == "RGBA":
        out = io.BytesIO()
        picture.save(out, "PNG")
        if out.tell() <= _HEAVIEST_PNG:
            return Prepared(out.getvalue(), "image/png", *picture.size)
        if picture.mode == "RGBA":
            white = Image.new("RGB", picture.size, "white")
            white.paste(picture, mask=picture.getchannel("A"))
            picture = white
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=_JPEG_QUALITY)
    return Prepared(out.getvalue(), "image/jpeg", *picture.size)


def _ordinary(picture: Image.Image) -> Image.Image:
    if picture.mode in ("RGB", "RGBA"):
        return picture
    if picture.mode.startswith("I;16") or picture.mode == "I":  # 16 bits: converted as it is, it would be all white
        return picture.convert("I").point(lambda value: value / 256).convert("L").convert("RGB")
    return picture.convert("RGBA" if picture.has_transparency_data else "RGB")


def open_image(name: str) -> Prepared | None:
    """The copy of the image at this path, or None when there is no file any more."""
    try:
        data = Path(name).read_bytes()
    except OSError:
        return None
    return prepare(data)
