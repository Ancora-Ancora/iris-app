"""The Workspace of an Owner: paths that cannot leave, and nothing replaced or deleted unseen."""

from __future__ import annotations

import errno
import os
import stat
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest

from iris.config import load_settings
from iris.workspace import workspace
from iris.workspace.workspace import (
    Changed,
    Entry,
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
        ws.create("taken.pdf", b"new")

    assert (disk(ws.folder), taken.lstat()) == before
    assert (ws.folder / "other.pdf").read_bytes() == b"other"
    if kind == "file":
        assert taken.read_bytes() == b"old"


def test_a_name_taken_in_the_meantime(ws, monkeypatch):
    ws.create("other.pdf", b"other")
    write_new_whole = workspace.write_new_whole

    def meanwhile(path, data):
        if path.name == "a.pdf":
            path.write_bytes(b"old")
        write_new_whole(path, data)

    monkeypatch.setattr(workspace, "write_new_whole", meanwhile)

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
    (ws.folder / ".~a.pdf").write_bytes(b"x")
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


def test_look(ws):
    assert ws.look("relazioni/a.md") is None
    assert not ws.folder.exists()

    ws.create("relazioni/a.md", b"abc")
    seen = ws.look("./relazioni//a.md")

    assert (seen.path, seen.size) == ("relazioni/a.md", 3)
    assert seen.modified.timestamp() == pytest.approx((ws.folder / "relazioni/a.md").stat().st_mtime)
    assert str((ws.folder / "relazioni/a.md").stat().st_ino) not in repr(seen)
    with pytest.raises(AttributeError):
        seen.path = "b.md"
    assert ws.look("nuova/a.md") is None


@pytest.fixture
def linked(ws):
    """A Workspace with a file, a folder, and links to them that stay inside."""
    ws.create("appunti.md", b"abc")
    ws.create("relazioni/marzo.md", b"marzo")
    (ws.folder / "link.md").symlink_to(ws.folder / "appunti.md")
    (ws.folder / "scorciatoia").symlink_to(ws.folder / "relazioni")
    (ws.folder / "vuoto.md").symlink_to(ws.folder / "missing.md")
    (ws.folder / "mark.md").symlink_to(ws.folder / ".iris")
    os.mkfifo(ws.folder / "pipe")
    return ws


@pytest.mark.parametrize(
    "path, told",
    [
        ("../a.md", "not a path of the workspace"),
        ("/etc/hosts", "not a path of the workspace"),
        (".", "not a path of the workspace"),
        (".iris", "hidden"),
        ("relazioni/.nascosto", "hidden"),
        (".cartella/a.md", "hidden"),
        ("relazioni/~$marzo.docx", "hidden"),
        ("relazioni", "folder"),
        ("link.md", "through a link"),
        ("vuoto.md", "through a link"),
        ("scorciatoia/marzo.md", "through a link"),
        ("scorciatoia/nuovo.md", "through a link"),
        ("appunti.md/a.md", "not a folder"),
        ("pipe", "not a file"),
    ],
)
def test_what_cannot_be_looked_at_to_be_written(linked, path, told):
    before = disk(linked.folder)
    with pytest.raises(WorkspaceError, match=told) as failed:
        linked.look(path)
    assert str(linked.folder) not in str(failed.value)
    assert disk(linked.folder) == before


@pytest.mark.parametrize("path", ["scorciatoia/nuovo.md", "scorciatoia/marzo.md", ".nascosto", "sub/~$a.md"])
def test_nothing_is_created_through_a_link_or_hidden(linked, path):
    before = disk(linked.folder)
    with pytest.raises(WorkspaceError, match="through a link|hidden"):
        linked.create(path, b"x")
    assert disk(linked.folder) == before


def test_no_look_on_the_read_only_view_nor_beside_a_foreign_mark(ws):
    with pytest.raises(ReadOnlyWorkspace):
        ws.read_only().look("a.md")
    assert not ws.folder.exists()

    ws.folder.mkdir(parents=True)
    (ws.folder / ".iris").write_bytes(b"of another program")
    with pytest.raises(WorkspaceError, match=r'"\.iris"'):
        ws.look("a.md")


def test_a_workspace_reached_through_a_link(tmp_path):
    (tmp_path / "altrove").mkdir()
    (tmp_path / "files").symlink_to(tmp_path / "altrove")
    ws = Workspace.for_user("anna", root=tmp_path / "files")
    ws.create("sub/a.md", b"abc")

    ws.replace(ws.look("sub/a.md"), b"de")
    assert ws.read("sub/a.md", 10) == b"de"
    assert ws.entries("sub") == [Entry("a.md", False, 2)]
    ws.delete(ws.look("sub/a.md"))
    assert ws.look("sub/a.md") is None


def rewritten(path):
    before = path.stat()
    time.sleep(0.02)  # a kernel with coarse times would give the same change time
    path.write_bytes(b"new")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def removed(path):
    path.unlink()


def swapped(path):
    other = path.with_name("other")
    other.write_bytes(b"new")
    os.replace(other, path)


def now_a_link(path):
    path.rename(path.with_name("moved.md"))
    path.symlink_to(path.with_name("moved.md"))


def folder_now_a_link(path):
    path.parent.rename(path.parent.with_name("moved"))
    path.parent.symlink_to(path.parent.with_name("moved"))


def contents(folder):
    return {name: (folder / name).read_bytes() for name in disk(folder) if (folder / name).is_file()}


@pytest.mark.parametrize("change", [rewritten, removed, swapped, now_a_link, folder_now_a_link])
@pytest.mark.parametrize("how", ["replace", "delete"])
def test_only_the_file_that_was_seen(ws, change, how):
    ws.create("sub/a.md", b"old")
    seen = ws.look("sub/a.md")
    change(ws.folder / "sub/a.md")
    before = disk(ws.folder), contents(ws.folder)

    with pytest.raises(Changed) as failed:
        ws.replace(seen, b"mine") if how == "replace" else ws.delete(seen)

    assert str(failed.value) == str(Changed())
    assert (disk(ws.folder), contents(ws.folder)) == before


@pytest.mark.parametrize("permissions", [0o600, 0o640])
def test_replace_and_delete(ws, permissions):
    ws.create("sub/a.md", b"old")
    path = ws.folder / "sub/a.md"
    path.chmod(permissions)

    assert ws.replace(ws.look("sub/a.md"), b"newer") == "sub/a.md"
    assert (path.read_bytes(), mode(path)) == (b"newer", permissions)
    assert disk(ws.folder) == [".iris", "sub", "sub/a.md"]

    assert ws.delete(ws.look("sub/a.md")) is None
    assert disk(ws.folder) == [".iris", "sub"]


def test_nothing_replaced_or_deleted_on_the_read_only_view(ws):
    ws.create("a.md", b"old")
    seen = ws.look("a.md")
    with pytest.raises(ReadOnlyWorkspace):
        ws.read_only().replace(seen, b"new")
    with pytest.raises(ReadOnlyWorkspace):
        ws.read_only().delete(seen)
    assert (ws.folder / "a.md").read_bytes() == b"old"


def test_a_change_made_while_the_new_file_is_written(ws, monkeypatch):
    ws.create("a.md", b"old")
    seen = ws.look("a.md")
    fdopen = os.fdopen

    def meanwhile(handle, *how):
        swapped(ws.folder / "a.md")
        return fdopen(handle, *how)

    monkeypatch.setattr(os, "fdopen", meanwhile)
    with pytest.raises(Changed):
        ws.replace(seen, b"mine")

    assert (ws.folder / "a.md").read_bytes() == b"new"
    assert disk(ws.folder) == [".iris", "a.md"]


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), OSError(errno.ENOSPC, "No space left on device", "/secret")])
@pytest.mark.parametrize("how", ["create", "replace"])
def test_a_write_interrupted_half_way(ws, monkeypatch, stop, how):
    ws.create("a.md", b"old")
    seen = ws.look("a.md")

    class Half:
        def __init__(self, handle, _):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *error):
            os.close(self.handle)

        def write(self, data):
            os.write(self.handle, data[:1])
            raise stop

    monkeypatch.setattr(os, "fdopen", Half)
    with pytest.raises(KeyboardInterrupt if isinstance(stop, KeyboardInterrupt) else WorkspaceError) as failed:
        ws.create("b.md", b"new") if how == "create" else ws.replace(seen, b"new")

    assert "/secret" not in str(failed.value)
    assert disk(ws.folder) == [".iris", "a.md"]
    assert (ws.folder / "a.md").read_bytes() == b"old"
    assert [file.path for file in ws.files(10).files] == ["a.md"]


def test_a_disk_without_hard_links(ws, monkeypatch):
    def refused(source, link):
        raise PermissionError(errno.EPERM, "Operation not permitted", str(source))

    monkeypatch.setattr(os, "link", refused)
    ws.create("a.md", b"old")
    with pytest.raises(NameTaken):
        ws.create("a.md", b"new")

    assert (ws.folder / "a.md").read_bytes() == b"old"


def test_a_replacement_marks_the_folder_the_person_filled(ws):
    ws.folder.mkdir(parents=True)
    (ws.folder / "a.md").write_bytes(b"of the person")
    assert not workspace.in_a_workspace(ws.folder)

    ws.replace(ws.look("a.md"), b"of IRIS")

    assert workspace.in_a_workspace(ws.folder)
    assert disk(ws.folder) == [".iris", "a.md"]


@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_nothing_is_touched_beside_a_foreign_mark(ws, kind):
    ws.folder.mkdir(parents=True)
    (ws.folder / "a.md").write_bytes(b"of the person")
    seen = ws.look("a.md")  # the foreign thing comes after
    mark = ws.folder / ".iris"
    if kind == "file":
        mark.write_bytes(b"of another program")
    elif kind == "folder":
        mark.mkdir()
    else:
        mark.symlink_to(ws.folder / "missing")
    before = disk(ws.folder)

    for write in (lambda: ws.create("b.md", b"x"), lambda: ws.replace(seen, b"x")):
        with pytest.raises(WorkspaceError, match=r'"\.iris"'):
            write()

    assert disk(ws.folder) == before
    assert (ws.folder / "a.md").read_bytes() == b"of the person"


def test_read(linked):
    for view in (linked, linked.read_only()):
        assert view.read("appunti.md", 3) == b"abc"
        assert view.read("link.md", 100) == b"abc"
        assert view.read("scorciatoia/marzo.md", 100) == b"marzo"


@pytest.mark.parametrize(
    "path, told",
    [
        ("appunti.md", "larger than 2 bytes"),
        (".iris", "hidden"),
        ("mark.md", "hidden"),
        ("relazioni/~$a.docx", "hidden"),
        ("relazioni", "folder"),
        ("missing.md", "no such file"),
        ("vuoto.md", "no such file"),
        ("appunti.md/a", "no such file"),
        ("pipe", "not a file"),
        ("../a.md", "not a path of the workspace"),
    ],
)
def test_what_cannot_be_read(linked, path, told):
    with pytest.raises(WorkspaceError, match=told) as failed:
        linked.read(path, 2)
    assert str(linked.folder) not in str(failed.value)


def test_entries(linked):
    (linked.folder / ".nascosto").write_bytes(b"x")
    (linked.folder / "~$a.docx").write_bytes(b"x")

    for view in (linked, linked.read_only()):
        expected = [Entry("appunti.md", False, 3), Entry("relazioni", True, None)]
        assert view.entries() == view.entries(".") == view.entries("") == expected
        assert view.entries("relazioni") == view.entries("scorciatoia") == [Entry("marzo.md", False, 5)]


@pytest.mark.parametrize(
    "path, told",
    [
        ("appunti.md", "a file, not a folder"),
        ("missing", "no such folder"),
        ("pipe", "not a folder"),
        (".cartella", "hidden"),
        ("..", "not a path of the workspace"),
    ],
)
def test_no_entries(linked, path, told):
    with pytest.raises(WorkspaceError, match=told) as failed:
        linked.entries(path)
    assert str(linked.folder) not in str(failed.value)


def test_a_workspace_not_there_has_no_entries(ws, tmp_path):
    assert ws.entries() == []
    with pytest.raises(WorkspaceError, match="no such folder"):
        ws.entries("sub")
    assert not (tmp_path / "files").exists()


def test_a_folder_name_the_disk_refuses_is_told_without_its_place(ws, tmp_path, monkeypatch):
    """As Python 3.12 does, which raises where later ones answer that it is no link."""
    ws.create("a.md", b"x")

    def refused(path):
        raise OSError(errno.ENAMETOOLONG, "File name too long", str(path))

    monkeypatch.setattr(Path, "is_symlink", refused)
    before = disk(tmp_path)
    for write in (lambda path: ws.look(path), lambda path: ws.create(path, b"x")):
        with pytest.raises(WorkspaceError) as failed:
            write("x" * 300 + "/a.md")
        assert str(tmp_path) not in str(failed.value)
    assert disk(tmp_path) == before


def test_entries_judge_a_name_as_the_files_do(ws):
    ws.create("sub/~nota.md", b"x")  # "~" means something only at the start of a path
    assert [entry.name for entry in ws.entries("sub")] == [file.path.split("/")[-1] for file in ws.files(10).files]
