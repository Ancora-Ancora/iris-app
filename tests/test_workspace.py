"""The Workspace of an Owner: paths that cannot leave, and nothing replaced."""

from __future__ import annotations

import errno
import os
import stat
from contextlib import contextmanager
from datetime import datetime

import pytest

from iris.config import load_settings
from iris.workspace import workspace
from iris.workspace.workspace import (
    Listing,
    NameTaken,
    OutsideWorkspace,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceError,
)


@pytest.fixture
def ws(tmp_path):
    return Workspace.for_user("anna", root=tmp_path / "files")


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def disk(folder):
    """Everything there is under the folder, links not followed."""
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))


def test_made_only_at_the_first_write(ws, tmp_path):
    ws.resolve("a.pdf")
    assert ws.files(10) == Listing((), 0)
    assert not (tmp_path / "files").exists()

    assert ws.create("relazioni/a.pdf", b"x") == "relazioni/a.pdf"

    root = tmp_path / "files"
    for folder in (root, root / "anna", root / "anna" / "lavoro", ws.folder / "relazioni"):
        assert mode(folder) == 0o700
    assert mode(ws.folder / "relazioni" / "a.pdf") == 0o600
    assert (ws.folder / "relazioni" / "a.pdf").read_bytes() == b"x"


def test_an_owner_that_looks_like_a_path(tmp_path):
    root = tmp_path / "files"
    odd = Workspace.for_user("../altro", root=root)

    assert odd.folder.resolve().is_relative_to(root.resolve())
    assert odd.folder != Workspace.for_user("altro", root=root).folder


def test_the_root_comes_from_the_settings():
    assert Workspace.for_user("local").folder == load_settings().files_path / "local" / "lavoro"


@pytest.mark.parametrize(
    "path",
    ["", "  ", ".", "./", "/etc/passwd", "~/x", "~anna/x", "a\0b", "a\\b", "../x", "a/../../x", "a/../x", "\ud800"],
)
def test_paths_that_are_refused(ws, tmp_path, path):
    with pytest.raises(OutsideWorkspace) as refused:
        ws.resolve(path)

    assert str(tmp_path) not in str(refused.value)
    with pytest.raises(OutsideWorkspace):
        ws.create(path, b"x")
    assert not (tmp_path / "files").exists()


def test_links_are_judged_where_they_lead(ws, tmp_path):
    other = Workspace.for_user("bruno", root=tmp_path / "files")
    other.create("doc.pdf", b"of bruno")
    ws.create("mine.pdf", b"x")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "x").write_bytes(b"secret")
    (ws.folder / "file").symlink_to(tmp_path / "outside" / "x")
    (ws.folder / "folder").symlink_to(tmp_path / "outside")
    (ws.folder / "theirs").symlink_to(other.folder / "doc.pdf")
    (ws.folder / "fine").symlink_to(ws.folder / "mine.pdf")

    for path in ("file", "folder/x", "theirs"):
        with pytest.raises(OutsideWorkspace):
            ws.resolve(path)
    assert ws.resolve("fine") == ws.folder.resolve() / "mine.pdf"

    (ws.folder / "loop").symlink_to(ws.folder / "back")
    (ws.folder / "back").symlink_to(ws.folder / "loop")
    for path in ("loop", "loop/x"):
        try:
            assert ws.resolve(path).is_relative_to(ws.folder.resolve())
        except OutsideWorkspace:
            pass


def test_a_path_that_does_not_exist_yet(ws, tmp_path):
    assert ws.resolve("relazioni/marzo.pdf") == ws.folder.resolve() / "relazioni/marzo.pdf"
    assert not (tmp_path / "files").exists()


def test_two_owners(tmp_path):
    a = Workspace.for_user("a", root=tmp_path / "files")
    b = Workspace.for_user("b", root=tmp_path / "files")
    a.create("doc.pdf", b"of a")
    b.create("own.pdf", b"of b")
    (b.folder / "link").symlink_to(a.folder / "doc.pdf")

    for path in (str(a.folder / "doc.pdf"), "../../a/lavoro/doc.pdf", "link"):
        with pytest.raises(OutsideWorkspace):
            b.resolve(path)
    assert not b.resolve("doc.pdf").exists()


def test_the_read_only_view(ws, tmp_path):
    view = ws.read_only()
    with pytest.raises(ReadOnlyWorkspace):
        view.create("a.pdf", b"x")
    with pytest.raises(ReadOnlyWorkspace):
        view.read_only().create("a.pdf", b"x")
    assert not (tmp_path / "files").exists()

    ws.create("a.pdf", b"x")

    assert view.folder == ws.folder
    assert view.resolve("a.pdf") == ws.resolve("a.pdf")
    assert view.files(10) == ws.files(10)
    with pytest.raises(ReadOnlyWorkspace):
        view.create("b.pdf", b"x")
    assert disk(ws.folder) == [".iris", "a.pdf"]  # the first marks the Workspace


@pytest.mark.parametrize("kind", ["file", "folder", "link to a file", "link that leads nowhere"])
def test_nothing_is_replaced(ws, kind):
    ws.create("other.pdf", b"other")
    taken = ws.folder / "taken.pdf"
    if kind == "file":
        taken.write_bytes(b"old")
    elif kind == "folder":
        taken.mkdir()
    elif kind == "link to a file":
        taken.symlink_to(ws.folder / "other.pdf")
    else:
        taken.symlink_to(ws.folder / "missing.pdf")
    before = disk(ws.folder), taken.lstat()

    with pytest.raises(NameTaken, match="taken.pdf"):
        ws.check_free("taken.pdf")
    with pytest.raises(NameTaken, match="taken.pdf"):
        ws.create("taken.pdf", b"new")

    assert (disk(ws.folder), taken.lstat()) == before
    assert (ws.folder / "other.pdf").read_bytes() == b"other"
    if kind == "file":
        assert taken.read_bytes() == b"old"


def test_a_name_taken_in_the_meantime(ws, monkeypatch):
    ws.create("a.pdf", b"old")
    monkeypatch.setattr(Workspace, "check_free", lambda self, path: None)

    with pytest.raises(NameTaken, match="a.pdf"):
        ws.create("a.pdf", b"new")

    assert (ws.folder / "a.pdf").read_bytes() == b"old"


def test_a_write_that_fails_leaves_nothing(ws, tmp_path, monkeypatch):
    class Full:
        def __init__(self, handle, how):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *error):
            os.close(self.handle)

        def write(self, data):
            os.write(self.handle, data[:1])
            raise OSError(errno.ENOSPC, "No space left on device", str(tmp_path))

    monkeypatch.setattr(os, "fdopen", Full)

    with pytest.raises(WorkspaceError, match="No space left on device") as failed:
        ws.create("nuova/a.pdf", b"xy")

    assert str(tmp_path) not in str(failed.value)
    assert not (tmp_path / "files").exists()


@pytest.mark.parametrize("path", ["nuova/" + "x" * 300, "a.pdf/b.pdf", "a.pdf/nuova/b.pdf"])
def test_a_path_the_disk_refuses(ws, tmp_path, path):
    ws.create("a.pdf", b"x")
    before = disk(tmp_path)

    with pytest.raises(WorkspaceError) as failed:
        ws.create(path, b"x")

    assert not isinstance(failed.value, NameTaken)
    assert str(tmp_path) not in str(failed.value)
    assert disk(tmp_path) == before


def test_no_document_without_the_mark_of_the_workspace(ws, tmp_path, monkeypatch):
    """Unmarked, it could be taken for a document of the person."""

    def full_for_the_mark(path, data):
        if path.name == ".iris":
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        write_new_whole(path, data)

    write_new_whole = workspace.write_new_whole
    monkeypatch.setattr(workspace, "write_new_whole", full_for_the_mark)
    with pytest.raises(WorkspaceError, match="No space left on device"):
        ws.create("a.pdf", b"x")
    assert not (tmp_path / "files").exists()


def test_two_programs_write_the_first_document_at_the_same_moment(ws, monkeypatch):
    """The mark is never seen in part: it would be taken for the file of another program."""
    fdopen, opened = os.fdopen, []

    def meanwhile(handle, *how):
        opened.append(handle)
        if len(opened) == 2:  # the document is written, the mark is about to be
            ws.create("b.pdf", b"b")
        return fdopen(handle, *how)

    monkeypatch.setattr(os, "fdopen", meanwhile)
    ws.create("a.pdf", b"a")

    assert disk(ws.folder) == [".iris", "a.pdf", "b.pdf"]
    assert workspace.in_a_workspace(ws.folder)


def test_the_workspace_is_marked_on_a_disk_without_hard_links(ws, monkeypatch):
    def refused(source, link):
        raise PermissionError(errno.EPERM, "Operation not permitted", str(source))

    monkeypatch.setattr(os, "link", refused)
    ws.create("a.pdf", b"a")

    assert disk(ws.folder) == [".iris", "a.pdf"]
    assert workspace.in_a_workspace(ws.folder)


@pytest.mark.parametrize("path", ["a.pdf/b.pdf", "a.pdf/nuova/b.pdf", "sub/a.pdf/b.pdf", "nowhere/b.pdf"])
def test_a_file_where_a_folder_is_needed_is_told(ws, path):
    ws.create("a.pdf", b"x")
    ws.create("sub/a.pdf", b"x")
    (ws.folder / "nowhere").symlink_to(ws.folder / "missing")
    with pytest.raises(WorkspaceError, match="^a part of the path is a file, .*not a folder") as failed:
        ws.create(path, b"x")
    assert str(ws.folder) not in str(failed.value)


def test_a_file_in_place_of_the_workspace_is_not_the_fault_of_the_path(ws):
    ws.folder.parent.mkdir(parents=True)
    ws.folder.write_bytes(b"x")
    with pytest.raises(WorkspaceError) as failed:
        ws.create("a.pdf", b"x")
    assert "part of the path" not in str(failed.value) and str(ws.folder) not in str(failed.value)


def test_the_refusal_is_true_also_for_a_link_and_does_not_tell_which(ws, tmp_path):
    ws.create("a.pdf", b"x")
    (ws.folder / "link.pdf").symlink_to(tmp_path / "secret.pdf")
    said = set()
    for path in ("link.pdf", "../x", "/etc/passwd"):
        with pytest.raises(OutsideWorkspace) as refused:
            ws.resolve(path)
        said.add(str(refused.value))
    [message] = said
    assert "or a link that leads out of it" in message and "secret" not in message


def test_files_newest_first(ws):
    for path, when in (("old.pdf", 1_000), ("sub/new.pdf", 3_000), ("middle.pdf", 2_000)):
        ws.create(path, b"x" * (when // 1_000))
        os.utime(ws.folder / path, (when, when))

    listing = ws.files(10)

    assert [(file.path, file.size) for file in listing.files] == [("sub/new.pdf", 3), ("middle.pdf", 2), ("old.pdf", 1)]
    assert listing.files[0].modified == datetime.fromtimestamp(3_000).astimezone()
    assert listing.files[0].modified.tzinfo is not None
    assert listing.total == 3
    assert (ws.files(2).files, ws.files(2).total) == (listing.files[:2], 3)


def test_what_is_not_listed(ws):
    ws.create("seen.pdf", b"x")
    ws.create("sub/seen.pdf", b"x")
    (ws.folder / ".hidden").write_bytes(b"x")
    (ws.folder / ".dir").mkdir()
    (ws.folder / ".dir" / "in.pdf").write_bytes(b"x")
    (ws.folder / "link").symlink_to(ws.folder / "seen.pdf")
    (ws.folder / "linked").symlink_to(ws.folder / "sub")
    (ws.folder / "a\\b.pdf").write_bytes(b"x")
    with open(os.path.join(os.fsencode(ws.folder), b"caff\xe8.pdf"), "wb"):
        pass

    listing = ws.files(10)

    assert sorted(file.path for file in listing.files) == ["seen.pdf", "sub/seen.pdf"]
    assert listing.total == 2


def test_a_workspace_that_cannot_be_read(ws, tmp_path):
    ws.folder.parent.mkdir(parents=True)
    ws.folder.write_bytes(b"x")

    with pytest.raises(WorkspaceError) as failed:
        ws.files(10)

    assert str(tmp_path) not in str(failed.value)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
@pytest.mark.parametrize("allowed", [0o000, 0o400])  # not opened; opened, but nothing is told of its files
def test_a_folder_that_cannot_be_read_hides_no_other(ws, allowed):
    for path in ("a.pdf", "closed/b.pdf", "sub/c.pdf"):
        ws.create(path, b"x")
    closed = ws.folder / "closed"
    closed.chmod(allowed)
    try:
        listing = ws.files(10)
    finally:
        closed.chmod(0o700)

    assert sorted(file.path for file in listing.files) == ["a.pdf", "sub/c.pdf"]
    assert listing.partial and not ws.files(10).partial


@pytest.mark.parametrize("folder", ["", "sub/"])
@pytest.mark.parametrize("asked", ["is_symlink", "is_dir", "is_file", "stat"])
@pytest.mark.parametrize(("error", "partial"), [(PermissionError(13, "no"), True), (FileNotFoundError(), False)])
def test_a_file_that_cannot_be_read_hides_no_other(ws, monkeypatch, folder, asked, error, partial):
    """An error of the disk on one file; one deleted meanwhile is not missing."""
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        ws.create(folder + name, b"x")
    scandir = os.scandir

    class Entry:
        def __init__(self, entry):
            self._entry = entry

        def __getattr__(self, name):
            if name == asked:
                raise error
            return getattr(self._entry, name)

    @contextmanager
    def scanned(path):
        with scandir(path) as entries:
            yield [Entry(entry) if entry.name == "b.pdf" else entry for entry in entries]

    monkeypatch.setattr(workspace.os, "scandir", scanned)
    listing = ws.files(10)
    assert sorted(file.path for file in listing.files) == [f"{folder}a.pdf", f"{folder}c.pdf"]
    assert (listing.total, listing.partial) == (2, partial)


def test_what_is_left_out_on_purpose_is_not_missing(ws):
    """Hidden files, links whatever their name, and the lock files of Office."""
    ws.create("a.pdf", b"x")
    ws.create(".~a.pdf", b"x")
    ws.create("sub/b.docx", b"x")
    for lock in ("~$a.docx", "sub/~$b.docx"):  # Word has the document open
        (ws.folder / lock).write_bytes(b"x")
    (ws.folder / "~link.pdf").symlink_to(ws.folder / "a.pdf")
    listing = ws.files(10)
    assert sorted(file.path for file in listing.files) == ["a.pdf", "sub/b.docx"]
    assert not listing.partial


@pytest.mark.parametrize("seconds", [1e15, 1e18, -1e12])
def test_a_date_no_calendar_holds_hides_no_file(ws, monkeypatch, seconds):
    """Not every disk can keep such a date, so the one of the calendar refuses it here."""
    ws.create("good.pdf", b"x")
    ws.create("odd.pdf", b"x")
    os.utime(ws.folder / "good.pdf", (1_000, 1_000))
    os.utime(ws.folder / "odd.pdf", (2_000, 2_000))

    class Calendar(datetime):
        @classmethod
        def fromtimestamp(cls, when, tz=None):
            return datetime.fromtimestamp(seconds if when == 2_000 else when, tz)

    monkeypatch.setattr(workspace, "datetime", Calendar)
    assert [(file.path, file.modified and file.modified.timestamp()) for file in ws.files(10).files] == [
        ("odd.pdf", None), ("good.pdf", 1_000),
    ]  # fmt: skip


@pytest.mark.parametrize("kind", ["file", "folder", "link that leads nowhere"])
def test_no_document_where_another_thing_has_the_name_of_the_mark(ws, kind):
    """It would leave the Workspace unmarked."""
    ws.folder.mkdir(parents=True)
    mark = ws.folder / ".iris"
    if kind == "file":
        mark.write_bytes(b"of another program")
    elif kind == "folder":
        mark.mkdir()
    else:
        mark.symlink_to(ws.folder / "missing")
    before = disk(ws.folder)

    with pytest.raises(WorkspaceError, match=r'"\.iris"'):
        ws.create("sub/a.pdf", b"x")

    assert disk(ws.folder) == before
