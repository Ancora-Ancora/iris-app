"""The files IRIS produces for one Owner, beside their Attachments.

The only place where a path that comes from the model or from the page becomes a file of the Workspace.
"""

from __future__ import annotations

import os
import stat
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from iris.config import load_settings
from iris.harness.folders import owner_folder, private_folder, write_new_whole, write_whole

FOLDER = "lavoro"
_MARK = ".iris"  # in a Workspace with files: a folder of the person may have the same name and place
# It is how the mark is recognised: another text would no longer know the Workspaces already there.
_MARK_TEXT = b"IRIS writes its documents in this folder, and never searches them. Do not delete this file.\n"
LEFT_OUT = (".", "~$")  # hidden files, and those Office keeps beside a document while it is open
_NOT_A_FOLDER = "a part of the path is a file, or a link that leads nowhere, not a folder: choose another path"
_NOT_THE_MARK = (
    f'the workspace holds something named "{_MARK}" that is not the file IRIS marks it with: '
    "nothing can be written until the person moves it away"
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


class HiddenName(WorkspaceError):
    def __init__(self) -> None:
        super().__init__("no part of the path may start with a dot or with ~$: such a file is hidden, and left alone")


class ThroughLink(WorkspaceError):
    def __init__(self) -> None:
        super().__init__(
            "the path goes through a link, and nothing is written, changed or deleted through one: "
            "name the file the link leads to"
        )


class NotAFile(WorkspaceError):
    pass


class Changed(WorkspaceError):
    """The page tells it by its text, which is therefore always the same."""

    def __init__(self) -> None:
        super().__init__("the file was changed, removed or replaced after it was shown: it is left as it is now")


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
class Seen:
    """A file as `look` found it: what may be shown of it, and by what `replace` and `delete` know it again."""

    path: str  # relative to the Workspace, with "/"
    size: int
    modified: datetime | None
    _identity: tuple[int, ...] = field(repr=False)


@dataclass(frozen=True)
class Entry:
    name: str
    folder: bool
    size: int | None  # None for a folder


@dataclass(frozen=True)
class Listing:
    files: tuple[WorkspaceFile, ...]
    total: int  # those found, listed or not
    partial: bool = False  # something could not be read or named: there may be others


class Workspace:
    """That of one Owner, whom the program names, never the model.

    A file is replaced or deleted only as `look` saw it, and nothing is written through a link.
    """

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

    def look(self, path: str) -> Seen | None:
        """For who is about to write: the file there, None when the name is free. Nothing is written."""
        target = self._place(path)
        if os.path.lexists(self._folder / _MARK) and not _marked(self._folder):
            raise WorkspaceError(_NOT_THE_MARK)
        try:
            status = os.lstat(target)
        except FileNotFoundError:
            return None
        except NotADirectoryError:
            raise WorkspaceError(_NOT_A_FOLDER) from None
        except OSError as error:
            raise _of_the_disk(error) from None
        if stat.S_ISLNK(status.st_mode):
            raise ThroughLink
        _only_a_file(status)
        return Seen(self._relative(target), status.st_size, _moment(status.st_mtime), _identity_of(status))

    def create(self, path: str, data: bytes) -> str:
        """Write a new file, making the folders it needs, and mark the Workspace; its path in the Workspace."""
        target = self._place(path)
        # A link that leads nowhere takes the name too.
        if os.path.lexists(target):
            raise NameTaken(path)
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
                write_new_whole(target, data)
            except FileExistsError:
                raise NameTaken(path) from None
            try:
                self._mark()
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
        return self._relative(target)

    def replace(self, seen: Seen, data: bytes) -> str:
        """Put `data` in the place of the file that was seen, which keeps who may read it; its path."""
        target, status = self._as_seen(seen)

        def mark_and_compare() -> None:
            self._mark()
            self._as_seen(seen)  # the last thing before the move

        try:
            write_whole(target, data, mode=stat.S_IMODE(status.st_mode), before=mark_and_compare)
        except OSError as error:
            self._as_seen(seen)  # a folder removed meanwhile is told as the change it is
            raise _of_the_disk(error) from None
        return seen.path

    def delete(self, seen: Seen) -> None:
        target, _ = self._as_seen(seen)
        try:
            target.unlink()
        except FileNotFoundError:
            raise Changed from None
        except OSError as error:
            raise _of_the_disk(error) from None

    def read(self, path: str, most: int) -> bytes:
        """The whole file, of at most `most` bytes; also by a link that stays inside."""
        found = self._to_read(path)
        try:
            # Without waiting: a pipe would be waited for ever, also one put there a moment ago.
            handle = os.open(found, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
            try:
                _only_a_file(os.fstat(handle))
                with os.fdopen(handle, "rb", closefd=False) as file:
                    data = file.read(most + 1)
            finally:
                os.close(handle)
        except (FileNotFoundError, NotADirectoryError):
            raise WorkspaceError("there is no such file") from None
        except OSError as error:
            raise _of_the_disk(error) from None
        if len(data) > most:
            raise WorkspaceError(f"the file is larger than {most:,} bytes")
        return data

    def find(self, path: str) -> tuple[str, bool]:
        """Where a path to be read leads: its path in the Workspace, `""` for itself, and whether it is a folder.

        `""` and `"."` are the Workspace itself, there or not.
        """
        if path in ("", "."):
            return "", True
        found = self._to_read(path)
        try:
            status = os.stat(found)
        except (FileNotFoundError, NotADirectoryError):
            raise WorkspaceError("there is no such file or folder") from None
        except OSError as error:
            raise _of_the_disk(error) from None
        inside = found.relative_to(self._folder.resolve()).as_posix()
        return "" if inside == "." else inside, stat.S_ISDIR(status.st_mode)

    def entries(self, path: str = "") -> list[Entry]:
        """What one folder holds, by name; `""` and `"."` are the Workspace itself, empty when not there yet."""
        itself = path in ("", ".")
        folder = self._folder if itself else self._to_read(path)
        found: list[Entry] = []
        try:
            with os.scandir(folder) as scanned:
                for entry in scanned:
                    inside = entry.name if itself else f"{Path(path).as_posix()}/{entry.name}"
                    if entry.name.startswith(LEFT_OUT) or _refused(inside):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            found.append(Entry(entry.name, True, None))
                        elif entry.is_file(follow_symlinks=False):  # neither a link nor a pipe
                            found.append(Entry(entry.name, False, entry.stat(follow_symlinks=False).st_size))
                    except FileNotFoundError:  # gone meanwhile
                        continue
                    except OSError as error:
                        raise _of_the_disk(error) from None  # left out, the folder would pass for empty
        except FileNotFoundError:
            if itself:
                return []
            raise WorkspaceError("there is no such folder") from None
        except NotADirectoryError:
            raise WorkspaceError("that is a file, not a folder") from None
        except OSError as error:
            raise _of_the_disk(error) from None
        return sorted(found, key=lambda entry: entry.name)

    def _place(self, path: str) -> Path:
        """Where a write by this path goes: no link in any part, no hidden name."""
        if not self._writable:
            raise ReadOnlyWorkspace
        self.resolve(path)
        _no_hidden(Path(path))
        # Not what `resolve` gives: that follows a link made meanwhile, and would write its target.
        target = self._folder / path
        for folder in target.parents:
            if folder == self._folder:
                break
            try:
                if not folder.is_symlink():
                    continue
                leads_somewhere = folder.exists()
            except OSError as error:
                raise _of_the_disk(error) from None
            raise ThroughLink if leads_somewhere else WorkspaceError(_NOT_A_FOLDER)
        return target

    def _to_read(self, path: str) -> Path:
        found = self.resolve(path)
        _no_hidden(Path(path))
        _no_hidden(found.relative_to(self._folder.resolve()))  # a link must not open the mark
        return found

    def _as_seen(self, seen: Seen) -> tuple[Path, os.stat_result]:
        """The place and state of the file, `Changed` when it is no longer the one seen."""
        if not self._writable:
            raise ReadOnlyWorkspace
        try:
            target = self._place(seen.path)
            status = os.lstat(target)
        except (WorkspaceError, FileNotFoundError, NotADirectoryError):
            raise Changed from None
        except OSError as error:
            raise _of_the_disk(error) from None
        if _identity_of(status) != seen._identity or not stat.S_ISREG(status.st_mode):
            raise Changed
        return target, status

    def _mark(self) -> None:
        try:
            if not _marked(self._folder):
                # Whole at once: another program that saw it in part would take it for a foreign file.
                write_new_whole(self._folder / _MARK, _MARK_TEXT)
        except FileExistsError:
            if not _marked(self._folder):
                raise WorkspaceError(_NOT_THE_MARK) from None

    def _relative(self, target: Path) -> str:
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
    """Whether the file or folder, every link followed, is in a folder where IRIS wrote, or is that folder.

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


def _no_hidden(path: Path) -> None:
    if any(part.startswith(LEFT_OUT) for part in path.parts):
        raise HiddenName


def _only_a_file(status: os.stat_result) -> None:
    if stat.S_ISDIR(status.st_mode):
        raise NotAFile("that is a folder, not a file")
    if not stat.S_ISREG(status.st_mode):
        raise NotAFile("that is not a file that can be read or written")


def _identity_of(status: os.stat_result) -> tuple[int, ...]:
    # The change time moves with any write, also one that keeps size and date.
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _moment(seconds: float) -> datetime | None:
    try:
        return datetime.fromtimestamp(seconds).astimezone()
    except (OverflowError, OSError, ValueError):
        return None


def _of_the_disk(error: OSError) -> WorkspaceError:
    """The reason alone: the whole message of the error names the path on this computer."""
    return WorkspaceError(error.strerror or "the disk refused it")
