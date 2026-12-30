from pathlib import Path

import pytest

from iris import config
from iris.config import ConfigError
from iris.config.profiles import Profile, load_profile, mode_names
from tests.modes import write_mode

WHOLE = {"identity": '"V.md"', "skills": '["valigia"]', "tools": '["recall"]'}


def write_keys(folder: Path, values: dict[str, str], name: str = "viaggio") -> None:
    text = "".join(f"{key} = {value}\n" for key, value in values.items())
    (folder / f"{name}.toml").write_text(text, encoding="utf-8")


def refusal(folder: Path, name: str = "viaggio") -> str:
    with pytest.raises(ConfigError) as excinfo:
        load_profile(name, folder)
    text = str(excinfo.value)
    assert text.splitlines() == [text]
    return text


def file_refusal(folder: Path) -> str:
    """The refusal of the file `viaggio.toml`, without the file it begins with."""
    text = refusal(folder)
    start = f"{folder.name}/viaggio.toml: "
    assert text.startswith(start)
    return text.removeprefix(start)


def test_a_mode_is_one_file(tmp_path):
    write_mode(tmp_path, "viaggio", identity="V.md", skills=["valigia"], tools=["recall", "save_note"])
    assert load_profile("viaggio", tmp_path) == Profile(
        "viaggio", "V.md", ("valigia",), ("recall", "save_note")
    )


def test_without_a_folder_the_modes_of_the_project_are_read(tmp_path, monkeypatch):
    write_mode(tmp_path, "viaggio", identity="V.md")
    monkeypatch.setattr(config, "MODES_FOLDER", tmp_path)
    assert load_profile("viaggio") == Profile("viaggio", "V.md", (), ())


@pytest.mark.parametrize("name", ["../segreti", "Personal", "a/b", "", "a\n", ".", "è"])
def test_a_name_that_is_a_path_reads_no_file(name, tmp_path, monkeypatch):
    def read(*args, **kwargs):
        pytest.fail("a file was looked for")

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(Path, "open", read)
    text = refusal(tmp_path, name)
    assert text == f"a mode is named with lowercase letters, digits and hyphens, not {name!r}"


def test_an_unknown_mode_is_named_with_those_there_are(tmp_path):
    write_mode(tmp_path, "professional", identity="P.md")
    write_mode(tmp_path, "personal", identity="S.md")
    assert refusal(tmp_path, "ufficio") == "no mode is named ufficio: there are personal, professional"


@pytest.mark.parametrize("key", ["tools", "skills", "identity"])
def test_a_key_left_out_is_named(key, tmp_path):
    write_keys(tmp_path, {k: v for k, v in WHOLE.items() if k != key})
    assert file_refusal(tmp_path) == f"{key}: missing key"


@pytest.mark.parametrize("key", ["owner", "approval", "risk", "max_turns"])
def test_a_key_for_what_a_mode_does_not_decide_is_refused(key, tmp_path):
    write_keys(tmp_path, {**WHOLE, key: '"x"'})
    assert file_refusal(tmp_path) == f"{key}: unknown key"


def test_a_key_that_holds_a_line_break_stays_on_one_line(tmp_path):
    write_keys(tmp_path, {**WHOLE, '"a\\nb"': "1"})
    assert file_refusal(tmp_path) == "'a\\nb': unknown key"


@pytest.mark.parametrize(
    "key,value,problem",
    [
        ("tools", '"recall"', "not a list of names"),
        ("skills", "[1]", "not a list of names"),
        ("tools", '["recall", " "]', "not a list of names"),
        ("identity", "[]", "not a path"),
        ("identity", '"  "', "not a path"),
    ],
)
def test_a_value_of_another_type_is_refused(key, value, problem, tmp_path):
    write_keys(tmp_path, {**WHOLE, key: value})
    assert file_refusal(tmp_path) == f"{key}: {problem}"


@pytest.mark.parametrize("key", ["skills", "tools"])
def test_a_repeated_name_is_refused(key, tmp_path):
    write_keys(tmp_path, {**WHOLE, key: '["recall", "recall"]'})
    assert file_refusal(tmp_path) == f"{key}: 'recall' is listed twice"


@pytest.mark.parametrize(
    "content,problem",
    [
        (b"identity = \n", "not valid TOML: "),
        (b'identity = "a"\nidentity = "b"\n', "not valid TOML: "),
        (b"max_turns = " + b"9" * 5000, "not valid TOML: "),
        (b'identity = "caff\xe8"\n', "not valid UTF-8"),
    ],
)
def test_a_file_that_is_not_text_of_toml_is_refused(content, problem, tmp_path):
    (tmp_path / "viaggio.toml").write_bytes(content)
    assert file_refusal(tmp_path).startswith(problem)


def test_a_file_that_cannot_be_read_is_refused(tmp_path):
    (tmp_path / "viaggio.toml").mkdir()
    assert file_refusal(tmp_path).startswith("cannot be read: ")


def test_a_file_with_bom_and_crlf_is_read_as_the_others(tmp_path):
    text = "".join(f"{key} = {value}\r\n" for key, value in WHOLE.items())
    (tmp_path / "viaggio.toml").write_bytes(b"\xef\xbb\xbf" + text.encode())
    assert load_profile("viaggio", tmp_path) == Profile("viaggio", "V.md", ("valigia",), ("recall",))


def test_mode_names_are_the_sorted_names_of_the_files(tmp_path):
    for name in ("viaggio", "casa-2", "Personal"):
        write_mode(tmp_path, name, identity="V.md")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert mode_names(tmp_path) == ["casa-2", "viaggio"]
    assert mode_names(tmp_path / "missing") == []
