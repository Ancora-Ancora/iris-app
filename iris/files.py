"""The files of the Owner that IRIS may open: their Attachments and the documents.

The only place where a path that comes from the model or from the page becomes a file.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path

from iris.config import Settings
from iris.harness.folders import private_folder
from iris.harness.images import BadImage, Prepared, kind_of, prepare
from iris.harness.multimodal import build_content
from iris.harness.pdf import BadPdf, Pdf
from iris.schemas.media import PDF_TYPE, Content, ContentPart, MediaRef, image_label
from iris.schemas.text import visible_only

ATTACHMENTS = "allegati"
MOST = 4  # Attachments of a request
LARGEST = 20_000_000  # bytes
_SUFFIXES = {
    "image/png": (".png",), "image/jpeg": (".jpg", ".jpeg"), "image/webp": (".webp",), PDF_TYPE: (".pdf",),
}  # fmt: skip
_LONGEST_NAME = 120  # bytes, without the suffix
_COPIES = 16  # prepared images held, for the next requests


class Outside(Exception):
    """The path leads to nothing IRIS may open; the message may be shown."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or f"not a document nor an attachment: name one as {ATTACHMENTS}/<name>, or by its path in the documents")


class NotAttachable(Exception):
    """The file cannot be attached: why, and in `code` `type`, `size`, `count` or `missing`."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


class Files:
    """The files of one Owner, whom the program names, never the model."""

    def __init__(self, root: Path, owner: str, docs: Path | None = None) -> None:
        self._root = root
        self._folder = root / _folder_name(owner) / ATTACHMENTS
        self._docs = docs
        self._lock = threading.Lock()
        self._copies: dict[tuple[str, int, int], Prepared] = {}

    def attach(self, name: str, data: bytes) -> str:
        """Keep the file as it is; its name from now on, which is new when the one given is taken."""
        if len(data) > LARGEST:
            raise _too_large()
        kind = _checked(data)
        stem, suffix = _clean(name, kind)
        with self._lock:
            for folder in (self._root, self._folder.parent, self._folder):
                private_folder(folder)
            for path in sorted(self._folder.iterdir()):
                if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
                    return path.name
            number = 1
            while True:
                now = f"{stem}{'' if number == 1 else f'-{number}'}{suffix}"
                try:
                    _write_new(self._folder / now, data)
                    return now
                except FileExistsError:
                    number += 1

    def attach_file(self, path: str) -> str:
        """The same, for a file of this computer that the person names."""
        source = Path(path)
        try:
            if source.stat().st_size > LARGEST:
                raise _too_large()
            return self.attach(source.name, source.read_bytes())
        except OSError as error:
            raise NotAttachable(f"{path}: {error.strerror or 'it cannot be read'}", "missing") from None
        except NotAttachable as error:
            raise NotAttachable(f"{path}: {error}", error.code) from None

    def resolve(self, path: str) -> Path:
        """The file named: an Attachment as `allegati/<name>`, or a document; it may not be there."""
        given = Path(path)
        parts = given.parts
        if not parts or given.is_absolute() or "\0" in path or any(p.startswith((".", "~")) for p in parts):
            raise Outside
        marked = parts[0] == ATTACHMENTS
        attached = self._attachment(parts[1] if len(parts) == 2 and marked else path)
        document = self._document(given)
        try:
            for found in (attached, document) if marked else (document, attached):
                if found is not None and found.is_file():
                    return found
            other = Path(*parts[1:])  # a model may name a document so, but the Attachment may have been deleted
            if marked and len(parts) > 1 and (found := self._document(other)) and found.is_file():
                raise Outside(f'no attachment has this name now, but a document does: if that is meant, its path is "{other.as_posix()}"')
        except OSError:  # a name longer than a name can be
            raise Outside from None
        missing = attached if len(parts) == 2 and marked else document
        if missing is None or given == Path(ATTACHMENTS):
            raise Outside
        return missing

    def source(self, path: Path) -> str:
        """How the citations name a file that `resolve` gave."""
        if path.parent == self._folder.resolve():
            return path.name
        return path.relative_to(self._docs.resolve()).as_posix()

    def image(self, name: str) -> Prepared | None:
        """The copy to send of an Attachment; None when it is not there any more, or not an image."""
        path = self._attachment(name)
        try:
            found = path.stat()
            key = (name, found.st_size, found.st_mtime_ns)
            if key not in self._copies:
                copy = prepare(path.read_bytes())
                if len(self._copies) >= _COPIES:
                    self._copies.clear()
                self._copies[key] = copy
            return self._copies[key]
        except (AttributeError, OSError, BadImage, KeyError):
            return None

    def content(self, text: str, names: Sequence[str]) -> Content:
        """The request with its Attachments: an image is shown, a PDF is named to be read; each with what to do of it."""
        check_count(len(names))
        images, lines = [], []
        for name in names:
            path = self._attachment(name)
            if path is None or not path.is_file():
                raise NotAttachable("the file is not among the attachments", "missing")
            with path.open("rb") as file:
                kind = kind_of(file.read(16)) or ""
            if kind == PDF_TYPE:
                lines.append(f'[attached: {name}; read it with read_document, path "{ATTACHMENTS}/{name}"]')
            else:
                images.append(MediaRef(name, kind))
        if lines:
            text = "\n\n".join([text, "\n".join(lines)])
        if not images:
            return text
        try:
            parts = build_content(text, images, self.image)
        except BadImage as error:
            raise NotAttachable(str(error), "missing") from None
        for at, image in enumerate(images):  # said here: in the description of the Tools the model does not follow it
            how = (
                "if asked to save what it holds, one reminder for each thing to do, "
                f'and the text of every reminder or note ends with "({image.path})"'
            )
            parts[1 + 2 * at] = ContentPart("text", image_label(image.path, how))
        return parts

    def _attachment(self, name: str) -> Path | None:
        if not name or name != Path(name).name or "\0" in name:
            return None
        return _inside(self._folder / name, self._folder)

    def _document(self, path: Path) -> Path | None:
        """Judged with every link followed, but under the name given, as the index does."""
        if self._docs is None or _inside(self._docs / path, self._docs) is None:
            return None
        return self._docs.resolve() / path


def open_files(settings: Settings) -> Files:
    """Those of the Owner the settings name."""
    return Files(settings.files_path, settings.user, settings.docs_path)


def check_count(number: int) -> None:
    if number > MOST:
        raise NotAttachable(f"at most {MOST} files in a request", "count")


def _inside(path: Path, folder: Path) -> Path | None:
    """The file, once every link is followed, when it is in the folder."""
    path, folder = path.resolve(), folder.resolve()
    return path if path.is_relative_to(folder) else None


def _folder_name(owner: str) -> str:
    """The identifier, with what could mean something in a path written as %XX."""
    safe = "".join(
        c if (c.isascii() and c.isalnum()) or c in "-_" or (c == "." and 0 < at < len(owner) - 1)
        else "".join(f"%{byte:02X}" for byte in c.encode("utf-8", "surrogatepass"))
        for at, c in enumerate(owner)
    )  # fmt: skip
    return safe or "%"


def _too_large() -> NotAttachable:
    return NotAttachable(f"the file is larger than {LARGEST // 1_000_000} MB", "size")


def _checked(data: bytes) -> str:
    """Its type, once opened: one that cannot be opened is found out now; a page damaged inside a PDF, when it is read."""
    kind = kind_of(data)
    if kind is None:
        raise NotAttachable("only PNG, JPEG or WebP images and PDFs can be attached", "type")
    try:
        Pdf(data) if kind == PDF_TYPE else prepare(data)
    except (BadPdf, BadImage) as error:
        raise NotAttachable(str(error), "type") from None
    return kind


def _clean(name: str, kind: str) -> tuple[str, str]:
    """A name of one visible line that is no path, and a suffix that says what the file is."""
    name = " ".join(visible_only(re.split(r"[/\\]", name)[-1].replace("\0", "")).split()).lstrip(".~ ")
    stem, suffix = os.path.splitext(name)
    if suffix.lower() not in _SUFFIXES[kind]:
        stem, suffix = name, _SUFFIXES[kind][0]
    stem = stem.encode("utf-8", "ignore")[:_LONGEST_NAME].decode("utf-8", "ignore").strip()
    return stem or "allegato", suffix


def _write_new(path: Path, data: bytes) -> None:
    """`FileExistsError` when the name is taken: nothing is ever replaced."""
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
