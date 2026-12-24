"""Contents with images, for a message to the model."""

from __future__ import annotations

from collections.abc import Callable

from iris.harness.images import BadImage, Prepared, open_image
from iris.schemas.media import ContentPart, MediaRef, image_label


def build_content(
    text: str, media: list[MediaRef], images: Callable[[str], Prepared | None] = open_image
) -> list[ContentPart]:
    """The text, then each image after its name; the bytes are read again when a request leaves."""
    parts = [ContentPart("text", text)]
    for ref in media:
        copy = images(ref.path)
        if copy is None:
            raise BadImage("the image is not there")
        parts.append(ContentPart("text", image_label(ref.path)))
        named = {"name": ref.path, "mime_type": copy.mime_type, "width": copy.width, "height": copy.height}
        parts.append(ContentPart("image", named))
    return parts
