"""Files with what is the person's: only they can read them, and none is ever there in part."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path


def private_folder(folder: Path) -> None:
    """Make the folder when it is missing, readable by its owner only."""
    if not folder.is_dir():
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)


def owner_folder(owner: str) -> str:
    """The identifier, with what could mean something in a path written as %XX."""
    safe = "".join(
        c if (c.isascii() and c.isalnum()) or c in "-_" or (c == "." and 0 < at < len(owner) - 1)
        else "".join(f"%{byte:02X}" for byte in c.encode("utf-8", "surrogatepass"))
        for at, c in enumerate(owner)
    )  # fmt: skip
    return safe or "%"


def write_new(path: Path, data: bytes) -> None:
    """`FileExistsError` when the name is taken: nothing is ever replaced."""
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_new_whole(path: Path, data: bytes) -> None:
    """As `write_new`, and whoever reads finds all of it or nothing; not so on a disk without hard links."""
    handle, beside = tempfile.mkstemp(prefix=".", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        try:
            os.link(beside, path)
        except FileExistsError:
            raise
        except OSError:
            write_new(path, data)
    finally:
        Path(beside).unlink(missing_ok=True)


def write_whole(path: Path, data: bytes, *, mode: int | None = None, before: Callable[[], None] | None = None) -> None:
    """Write beside it, then put it in place: whoever reads finds all of it or nothing.

    `mode` is that of the new file, else its owner's alone. `before` is called when the new file is
    finished, right before the move: what it raises leaves the old one in place.
    """
    handle, beside = tempfile.mkstemp(prefix=".", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        if mode is not None:
            os.chmod(beside, mode)
        if before is not None:
            before()
        os.replace(beside, path)
    except BaseException:
        Path(beside).unlink(missing_ok=True)
        raise
