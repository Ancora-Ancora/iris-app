import inspect
import locale

import pytest

from iris.harness.prompt_loader import load_system_prompt


def test_returns_stripped_content(tmp_path):
    f = tmp_path / "SOUL.md"
    f.write_text("\n  Sei IRIS.\n\n", encoding="utf-8")
    assert load_system_prompt(f) == "Sei IRIS."


def test_reads_afresh_on_every_call(tmp_path):
    f = tmp_path / "SOUL.md"
    f.write_text("one", encoding="utf-8")
    assert load_system_prompt(f) == "one"
    f.write_text("two", encoding="utf-8")
    assert load_system_prompt(f) == "two"


def test_missing_file_names_it(tmp_path):
    f = tmp_path / "nope.md"
    with pytest.raises(FileNotFoundError) as exc:
        load_system_prompt(f)
    assert str(f) in str(exc.value)


def test_empty_file_names_it(tmp_path):
    f = tmp_path / "SOUL.md"
    f.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_system_prompt(f)
    assert str(f) in str(exc.value)


def test_utf8_accents_regardless_of_locale(tmp_path, monkeypatch):
    f = tmp_path / "SOUL.md"
    f.write_text("Perché è così", encoding="utf-8")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "ascii")
    assert load_system_prompt(f) == "Perché è così"


def test_directory_as_identity_names_it(tmp_path):
    with pytest.raises(ValueError) as exc:
        load_system_prompt(tmp_path)
    assert str(tmp_path) in str(exc.value)


def test_non_utf8_identity_names_it(tmp_path):
    f = tmp_path / "SOUL.md"
    f.write_bytes(b"caff\xe8 \xff")
    with pytest.raises(ValueError) as exc:
        load_system_prompt(f)
    assert str(f) in str(exc.value)
    assert "UTF-8" in str(exc.value)


def test_bom_is_not_in_the_prompt(tmp_path):
    f = tmp_path / "SOUL.md"
    f.write_bytes(b"\xef\xbb\xbfSei IRIS.\n")
    assert load_system_prompt(f) == "Sei IRIS."


def test_signature_matches_the_course_contract():
    signature = inspect.signature(load_system_prompt)
    assert list(signature.parameters) == ["identity_path"]
    assert signature.parameters["identity_path"].annotation is str
    assert signature.return_annotation is str
