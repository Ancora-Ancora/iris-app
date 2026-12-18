import re

import pytest

from iris.harness.context_archive import MAX_LINE, ContextArchive
from iris.harness.tokens import estimate

NOTE = re.compile(r"\n\[cut: lines (\d+)-(\d+) of (\d+), counting from 0; read on with offset=(\d+)\]\Z")


def test_refs_and_kinds():
    archive = ContextArchive()
    assert archive.save("x", "tool_result") == "arc-1"
    assert archive.save("y", "compacted") == "arc-2"
    assert ContextArchive().save("z", "tool_result") == "arc-1"
    with pytest.raises(ValueError):
        archive.save("x", "other")


def test_plain_reads_have_no_note():
    lines = [f"line {i}" for i in range(400)]
    archive = ContextArchive()
    ref = archive.save("\n".join(lines), "tool_result")
    assert archive.read(ref, 35, 5) == "\n".join(lines[35:40])
    assert archive.read(ref, 390, 200) == "\n".join(lines[390:])


def test_roundtrip_keeps_line_endings():
    archive = ContextArchive()
    text = "a\r\n\n  b\n"
    assert archive.read(archive.save(text, "tool_result"), 0, 200) == text


def test_long_line_is_split_and_followed_to_the_end():
    archive = ContextArchive()
    text = "x" * 20_000
    ref = archive.save(text, "tool_result")
    assert archive.size(ref) == (100, estimate(text), True)
    assert MAX_LINE == 200
    pieces, offset = [], 0
    while True:
        out = archive.read(ref, offset, 200)
        m = NOTE.search(out)
        if not m:
            pieces.append(out.replace("\n", ""))
            break
        pieces.append(out[: m.start()].replace("\n", ""))
        offset = int(m.group(4))
    assert "".join(pieces) == text


def test_cut_read_respects_cap_and_makes_progress():
    lines = [f"{i:03d} " + "y" * 86 for i in range(400)]
    assert all(len(line) == 90 for line in lines)
    archive = ContextArchive(max_read_tokens=2000)
    ref = archive.save("\n".join(lines), "tool_result")
    assert archive.size(ref) == (400, estimate("\n".join(lines)), False)
    got, offset = [], 0
    while offset < 400:
        out = archive.read(ref, offset, 400)
        assert estimate(out) <= 2000
        m = NOTE.search(out)
        if m:
            a, b, n, nxt = map(int, m.groups())
            body = out[: m.start()].split("\n")
            assert (a, n, nxt) == (offset, 400, b + 1)
            assert len(body) == b - a + 1
            offset = nxt
        else:
            body = out.split("\n")
            offset += len(body)
        got.extend(body)
    assert got == lines


def test_one_line_always_fits_at_minimum_cap():
    lines = ["\U0001f600" * 50 for _ in range(10)]  # 200 characters of 4 bytes
    archive = ContextArchive(max_read_tokens=500)
    ref = archive.save("\n".join(lines), "tool_result")
    offset = 0
    while offset < 10:
        out = archive.read(ref, offset, 10)
        assert estimate(out) <= 500
        assert lines[offset] in out
        m = NOTE.search(out)
        offset = int(m.group(4)) if m else 10


def test_errors():
    archive = ContextArchive()
    ref = archive.save("\n".join(["l"] * 400), "tool_result")
    with pytest.raises(KeyError):
        archive.read("arc-99")
    with pytest.raises(KeyError):
        archive.size("arc-99")
    with pytest.raises(ValueError, match="400 lines"):
        archive.read(ref, 400)
    with pytest.raises(ValueError):
        archive.read(ref, -1)
    with pytest.raises(ValueError):
        archive.read(ref, 0, 0)
