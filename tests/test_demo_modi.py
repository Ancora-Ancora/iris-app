import re
from pathlib import Path

import pytest

from iris.demo_modi import main

ROOT = Path(__file__).parent.parent
MODES = {
    "personal": ("SOUL.md", "journal, shopping-list", "journal"),
    "professional": ("SOUL.professional.md", "meeting-notes, document-brief", "meeting-notes"),
}
TOKENS = re.compile(r"(\d+) with the names alone, (\d+) with every skill whole")


def first_tone_line(identity):
    text = (ROOT / identity).read_text(encoding="utf-8")
    return text.split("## Tone\n", 1)[1].strip().splitlines()[0]


def shown(out):
    """The lines of each request shown, as a dictionary of what is before the colon."""
    blocks = [block for block in out.split("\n\n") if block.startswith("request: ")]
    return [dict(line.strip().split(": ", 1) for line in block.splitlines()) for block in blocks]


def test_two_modes_compared(capsys):  # Demo of the Modes without a key
    assert main([]) == 0
    blocks = shown(capsys.readouterr().out)
    assert [block["mode"] for block in blocks] == ["personal", "personal", "professional", "professional"]
    assert [block["request"] for block in blocks[:2]] == [block["request"] for block in blocks[2:]]
    for number, block in enumerate(blocks):
        identity, named, loaded = MODES[block["mode"]]
        assert block["identity"] == identity
        assert block["tone"] == first_tone_line(identity)
        assert block["skills named"] == named
        assert block["skill loaded"] == (loaded if number % 2 == 0 else "none")
        alone, whole = map(int, TOKENS.fullmatch(block["tokens of the first request"]).groups())
        assert 0 < alone < whole


def test_nothing_of_the_person_is_read_or_written(capsys, tmp_path, monkeypatch):
    assert main([]) == 0
    expected = capsys.readouterr().out
    settings = "IRIS_MODE=nobody\nIRIS_IDENTITY=missing.md\nIRIS_CONTEXT_MAX_TOKENS=1\n"
    (tmp_path / ".env").write_text(settings, encoding="utf-8")
    database = tmp_path / "kept.sqlite3"
    database.write_bytes(b"not a database")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("IRIS_DB", str(database))
    monkeypatch.setenv("IRIS_IDENTITY", "missing.md")
    monkeypatch.setenv("IRIS_MAX_TURNS", "not a number")

    assert main([]) == 0

    assert capsys.readouterr().out == expected
    assert (tmp_path / ".env").read_text(encoding="utf-8") == settings
    assert database.read_bytes() == b"not a database"
    assert sorted(path.name for path in tmp_path.iterdir()) == [".env", "kept.sqlite3"]


def test_it_takes_no_argument():
    with pytest.raises(SystemExit) as stop:
        main(["personal"])
    assert stop.value.code == 2
