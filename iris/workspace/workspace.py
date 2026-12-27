"""The files IRIS produces for one Owner, beside their Attachments.

The only place where a path that comes from the model or from the page becomes a file of the Workspace.
"""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from iris.config import load_settings
from iris.harness.folders import owner_folder, private_folder, write_new, write_new_whole

FOLDER = "lavoro"
_MARK = ".iris"  # in a Workspace with files: a folder of the person may have the same name and place
# It is how the mark is recognised: another text would no longer know the Workspaces already there.
_MARK_TEXT = b"IRIS writes its documents in this folder, and never searches them. Do not delete this file.\n"
LEFT_OUT = (".", "~$")  # hidden files, and those Office keeps beside a document while it is open
_NOT_A_FOLDER = "a part of the path is a file, or a link that leads nowhere, not a folder: choose another path"
_NOT_THE_MARK = (
    f'the workspace holds something named "{_MARK}" that is not the file IRIS marks it with: '
    "no document can be created until the person moves it away"
)


class WorkspaceError(Exception):
    """What could not be done; the message may be shown, and holds no path of this computer."""


class OutsideWorkspace(WorkspaceError):
    def __init__(self) -> None:
        super().__init__(
            "not a path of the workspace, or a link that leads out of it: "
            "name a file by its path relative to the workspace, without .."
        )


class ReadOnlyWorkspace(WorkspaceError):
    def __init__(self) -> None:
        super().__init__("the workspace can only be read here")


class NameTaken(WorkspaceError):
    def __init__(self, path: str) -> None:
        # The name last: it may be long, and the end of an error is cut.
        super().__init__(f'the name is already there, and nothing is replaced: choose another one, not "{path}"')


@dataclass(frozen=True)
class WorkspaceFile:
    path: str  # relative to the Workspace, with "/"
    size: int
    modified: datetime | None  # aware, local; None when no calendar holds it


@dataclass(frozen=True)
class Listing:
    files: tuple[WorkspaceFile, ...]
    total: int  # those found, listed or not
    partial: bool = False  # something could not be read or named: there may be others


class Workspace:
    """That of one Owner, whom the program names, never the model. No method replaces or deletes."""

    def __init__(self, root: Path, owner: str, writable: bool = True) -> None:
        self._root = root.absolute()
        self._owner = owner
        self._folder = self._root / owner_folder(owner) / FOLDER
        self._writable = writable

    @classmethod
    def for_user(cls, user_id: str, *, root: Path | None = None) -> Workspace:
        return cls(load_settings().files_path if root is None else root, user_id)

    @property
    def folder(self) -> Path:
        """It may not be there: the first write makes it."""
        return self._folder

    def read_only(self) -> Workspace:
        return Workspace(self._root, self._owner, writable=False)

    def resolve(self, path: str) -> Path:
        """The place of the file, with every link followed; it may not be there."""
        if _refused(path):
            raise OutsideWorkspace
        try:
            folder = self._folder.resolve()
            found = (folder / path).resolve()
        except (OSError, RuntimeError, ValueError):
            raise OutsideWorkspace from None
        if not found.is_relative_to(folder):
            raise OutsideWorkspace
        return found

    def check_free(self, path: str) -> None:
        """Whether a new file can have this path; nothing is written."""
        self.resolve(path)
        # The path as given: a link that leads nowhere takes the name too.
        if os.path.lexists(self._folder / path):
            raise NameTaken(path)

    def create(self, path: str, data: bytes) -> str:
        """Write a new file, making the folders it needs, and mark the Workspace; its path in the Workspace."""
        if not self._writable:
            raise ReadOnlyWorkspace
        self.check_free(path)
        # Not what `resolve` gives: that follows a link made meanwhile, and would write its target.
        target = self._folder / path
        made: list[Path] = []
        try:
            folder = self._root
            for part in ("", *target.parent.relative_to(self._root).parts):
                folder /= part
                if not folder.is_dir():
                    try:
                        private_folder(folder)
                    except FileExistsError:
                        if self._folder not in folder.parents:
                            raise
                        raise WorkspaceError(_NOT_A_FOLDER) from None
                    made.append(folder)
            try:
                write_new(target, data)
            except FileExistsError:
                raise NameTaken(path) from None
            try:
                try:
                    if not _marked(self._folder):
                        # Whole at once: another program that saw it in part would take it for a foreign file.
                        write_new_whole(self._folder / _MARK, _MARK_TEXT)
                except FileExistsError:
                    if not _marked(self._folder):
                        raise WorkspaceError(_NOT_THE_MARK) from None
            except BaseException:
                target.unlink(missing_ok=True)
                raise
        except BaseException as error:
            for folder in reversed(made):
                with suppress(OSError):  # not empty: someone else is using it
                    folder.rmdir()
            if isinstance(error, OSError):
                raise _of_the_disk(error) from None
            raise
        return target.relative_to(self._folder).as_posix()

    def files(self, most: int) -> Listing:
        """The newest first, without hidden files, links and lock files of Office; `partial` when others may be missing."""
        found: list[tuple[float, str, int]] = []
        partial = False
        folders = [""]
        while folders:
            inside = folders.pop()
            try:
                with os.scandir(self._folder / inside) as entries:
                    for entry in entries:
                        path = f"{inside}/{entry.name}" if inside else entry.name
                        if entry.name.startswith(LEFT_OUT):
                            continue
                        try:  # each question may ask the disk, and its error is of this file alone
                            if entry.is_symlink():
                                continue
                            if _refused(path):
                                partial = True  # no page could ask for it
                            elif entry.is_dir(follow_symlinks=False):
                                folders.append(path)
                            elif entry.is_file(follow_symlinks=False):
                                status = entry.stat(follow_symlinks=False)
                                found.append((status.st_mtime, path, status.st_size))
                        except FileNotFoundError:  # gone meanwhile
                            continue
                        except OSError:
                            partial = True
            except FileNotFoundError:
                continue
            except OSError as error:
                if not inside:
                    raise _of_the_disk(error) from None
                partial = True  # it must not hide the others, nor pass for empty
        found.sort(key=lambda file: (-file[0], file[1]))
        newest = (WorkspaceFile(path, size, _moment(when)) for when, path, size in found[:most])
        return Listing(tuple(newest), len(found), partial)


def in_a_workspace(path: Path) -> bool:
    """Whether the file or folder, every link followed, is in a folder that `create` marked, or is that folder.

    The mark alone says it: a Workspace may be reached through a link, and lie outside the folder of the files.
    """
    path = path.resolve()
    return any(_marked(folder) for folder in (path, *path.parents))


def _marked(folder: Path) -> bool:
    """By what the mark says: another program may give a file the same name."""
    mark = folder / _MARK
    try:
        if not mark.is_file():  # opening a pipe would wait for ever
            return False
        with mark.open("rb") as file:
            return file.read(len(_MARK_TEXT)) == _MARK_TEXT
    except OSError:
        return False


def _refused(path: str) -> bool:
    """What the text alone says is no path of a Workspace."""
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return True
    given = Path(path)
    return (
        not path.strip()
        or not given.parts  # "." names the folder, not a file in it
        or bool(given.anchor)
        or path.startswith("~")
        or "\0" in path
        or "\\" in path
        or ".." in given.parts
    )


def _moment(seconds: float) -> datetime | None:
    try:
        return datetime.fromtimestamp(seconds).astimezone()
    except (OverflowError, OSError, ValueError):
        return None


def _of_the_disk(error: OSError) -> WorkspaceError:
    """The reason alone: the whole message of the error names the path on this computer."""
    return WorkspaceError(error.strerror or "the disk refused it")
