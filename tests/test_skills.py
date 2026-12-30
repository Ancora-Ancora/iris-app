import builtins
import json
from pathlib import Path

import pytest

from iris.config import ConfigError
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.skills import Skill, read_skill, skill_names, skills_text, with_skills
from iris.tools import load_skill
from iris.tools.registry import ToolRegistry
from tests.modes import write_skill


def registry(*skills):
    tools = ToolRegistry()
    tools.register(load_skill.SPEC, load_skill.make(skills))
    return tools


def ask(tools, **arguments):
    return tools.execute(ToolCall("1", load_skill.NAME, json.dumps(arguments)))


def refused(folder, name="diario"):
    """The one line of the error that reading the Skill gives."""
    with pytest.raises(ConfigError) as caught:
        read_skill(name, folder)
    text = str(caught.value)
    assert "\n" not in text
    return text


def raw(folder, data, name="diario"):
    (folder / name).mkdir()
    (folder / name / "SKILL.md").write_bytes(data)


def test_a_skill_of_the_standard_is_accepted_and_its_other_keys_do_nothing(tmp_path):
    write_skill(tmp_path, "diario", front="name: diario\ndescription: Fa una cosa.\nlicense: MIT\nallowed-tools: send_message")
    write_skill(tmp_path / "plain", "diario")
    skill = read_skill("diario", tmp_path)
    assert skill == read_skill("diario", tmp_path / "plain") == Skill("diario", "Fa una cosa.", "Passo uno.", {})


@pytest.mark.parametrize("written", [
    "description: >\n  Scrive il diario\n  da poche domande.",
    "description: |\n  Scrive il diario\n\n  da poche domande.",
    'description: "Scrive il diario\n  da poche domande."',
    "description: Scrive il diario\n  da poche domande.",
])
def test_a_description_on_several_lines_is_whole_on_one(tmp_path, written):
    write_skill(tmp_path, "diario", front=f"name: diario\n{written}")
    assert read_skill("diario", tmp_path).description == "Scrive il diario da poche domande."


def test_a_byte_order_mark_and_crlf_are_accepted(tmp_path):
    raw(tmp_path, b"\xef\xbb\xbf---\r\nname: diario\r\ndescription: Fa.\r\n---\r\n\r\nUno.\r\nDue.\r\n")
    assert read_skill("diario", tmp_path) == Skill("diario", "Fa.", "Uno.\nDue.", {})


def test_instructions_then_a_resource(tmp_path):
    write_skill(tmp_path, "diario", resources={"domande.md": "Com'è andata?\n\n", "altro.md": "x"})
    skill = read_skill("diario", tmp_path)
    assert list(skill.resources) == ["altro.md", "domande.md"]
    tools = registry(skill)
    assert tools.risk("load_skill") is RiskLevel.READ_ONLY
    first = ask(tools, name="diario")
    assert first.error is None
    assert first.content.startswith("Passo uno.\n\n")
    listing = first.content.removeprefix("Passo uno.\n\n")
    assert "\n" not in listing and "altro.md, domande.md" in listing and "`resource`" in listing
    assert ask(tools, name="diario", resource="domande.md").content == "Com'è andata?\n\n"


def test_instructions_alone_when_there_is_no_resource(tmp_path):
    write_skill(tmp_path, "diario")
    assert ask(registry(read_skill("diario", tmp_path)), name="diario").content == "Passo uno."


def test_a_skill_that_is_not_enabled_is_an_error_that_lists_the_enabled_ones(tmp_path):
    for name in ("diario", "spesa", "altra"):
        write_skill(tmp_path, name)
    tools = registry(read_skill("diario", tmp_path), read_skill("spesa", tmp_path))
    assert ask(tools, name="altra").error == "no skill named altra; skills: diario, spesa"
    assert ask(registry(), name="altra").error == "no skill named altra; skills: none"


@pytest.mark.parametrize("path", ["../../../.env", "/etc/passwd", "../SKILL.md"])
def test_a_path_in_place_of_a_name_opens_no_file(tmp_path, monkeypatch, path):
    write_skill(tmp_path, "diario", resources={"domande.md": "x"})
    write_skill(tmp_path, "spesa")
    tools = registry(read_skill("diario", tmp_path), read_skill("spesa", tmp_path))
    opened = []

    def opening(*args, **kwargs):
        opened.append(args)
        raise AssertionError("a file was opened")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", opening)
        patch.setattr(Path, "open", opening)
        patch.setattr(builtins, "open", opening)
        outcomes = [
            ask(tools, name="diario", resource=path),
            ask(tools, name="spesa", resource=path),
            ask(tools, name=path),
        ]
    assert opened == []
    assert outcomes[0].error == f"skill diario has no resource {path}; resources: domande.md"
    assert outcomes[1].error == f"skill spesa has no resource {path}; resources: none"
    assert outcomes[2].error.endswith("; skills: diario, spesa")


def test_links_are_neither_skills_nor_resources(tmp_path):
    folder = tmp_path / "skills"
    outside = write_skill(tmp_path / "outside", "linked", resources={"segreto.md": "x"})
    write_skill(folder, "diario", resources={"domande.md": "x"})
    (folder / "linked").symlink_to(outside)
    (folder / "diario" / "resources" / "link.md").symlink_to(outside / "resources" / "segreto.md")
    (folder / "file-linked").mkdir()
    (folder / "file-linked" / "SKILL.md").symlink_to(outside / "SKILL.md")
    write_skill(folder, "folder-linked")
    (folder / "folder-linked" / "resources").symlink_to(outside / "resources")
    assert skill_names(folder) == ["diario", "folder-linked"]
    assert list(read_skill("diario", folder).resources) == ["domande.md"]
    assert read_skill("folder-linked", folder).resources == {}
    assert "no such skill" in refused(folder, "linked")


def test_a_script_is_neither_run_nor_named(tmp_path):
    skill = write_skill(tmp_path, "diario")
    (skill / "scripts").mkdir()
    ran = tmp_path / "ran"
    script = skill / "scripts" / "fai.sh"
    script.write_text(f"#!/bin/sh\ntouch {ran}\n", encoding="utf-8")
    script.chmod(0o755)
    read = read_skill("diario", tmp_path)
    assert read.resources == {}
    assert ask(registry(read), name="diario").content == "Passo uno."
    assert not ran.exists()


def test_what_the_tool_gives_is_what_was_read(tmp_path):
    skill = write_skill(tmp_path, "diario", resources={"domande.md": "prima"})
    tools = registry(read_skill("diario", tmp_path))
    (skill / "SKILL.md").write_text("changed", encoding="utf-8")
    (skill / "resources" / "domande.md").write_text("dopo", encoding="utf-8")
    assert ask(tools, name="diario").content.startswith("Passo uno.")
    assert ask(tools, name="diario", resource="domande.md").content == "prima"


def test_what_is_listed(tmp_path):
    for name in ("diario", ".nascosta", "__pycache__", "Spesa", "spesa"):
        write_skill(tmp_path, name)
    (tmp_path / "vuota").mkdir()
    (tmp_path / "__init__.py").write_text("", encoding="utf-8")
    assert skill_names(tmp_path) == ["diario"]
    assert skill_names(tmp_path / "missing") == []
    assert "no such skill" in refused(tmp_path, "spesa")


def test_resources_listed(tmp_path):
    skill = write_skill(tmp_path, "diario", resources={"Guida.md": "a", "guida.md": "b", ".nascosta": "c", "note.md": "d"})
    (skill / "resources" / "sotto").mkdir()
    assert read_skill("diario", tmp_path).resources == {"note.md": "d"}


def test_the_names_are_listed_without_opening_a_file(tmp_path):
    raw(tmp_path, b"\xff not a skill")
    assert skill_names(tmp_path) == ["diario"]


@pytest.mark.parametrize("name", ["manca", "../diario", "due\nrighe"])
def test_a_name_that_is_no_skill_is_an_error_naming_the_file(tmp_path, name):
    write_skill(tmp_path / "skills", "diario")
    text = refused(tmp_path / "skills", name)
    assert "skills/" in text and "SKILL.md" in text and text.endswith(": no such skill")


@pytest.mark.parametrize(("front", "problem"), [
    ("name: diario", "description: missing"),
    ("name: diario\ndescription: '  '", "description: blank"),
    ('name: diario\ndescription: "\\u200B"', "description: blank"),
    ("name: diario\ndescription: 7", "description: not a string"),
    (f"name: diario\ndescription: {'a' * 1025}", "description: longer than 1024 characters"),
    ("description: Fa.", "name: missing"),
    ("name: altro\ndescription: Fa.", "name: not the name of its folder"),
    ("name: 123\ndescription: Fa.", "name: not a string"),
    ("- name\n- description", "front matter: not a mapping"),
    ("", "front matter: not a mapping"),
    ("name: [", "front matter: not valid YAML: "),
    ("name: diario\ndescription: 2020-13-45", "front matter: not valid YAML: "),
])
def test_a_malformed_front_matter(tmp_path, front, problem):
    write_skill(tmp_path, "diario", front=front)
    assert refused(tmp_path).startswith(f"skills/diario/SKILL.md: {problem}")


def test_the_limits_are_accepted(tmp_path):
    name = "a" * 64
    write_skill(tmp_path, name, description="b" * 1024)
    assert read_skill(name, tmp_path).description == "b" * 1024


def test_a_name_of_65_characters(tmp_path):
    name = "a" * 65
    write_skill(tmp_path, name)
    assert refused(tmp_path, name) == f"skills/{name}/SKILL.md: name: longer than 64 characters"


@pytest.mark.parametrize(("data", "problem"), [
    (b"name: diario\n", "does not open with a line ---"),
    (b"---\nname: diario\ndescription: Fa.\n", "no line --- closes the front matter"),
    (b"---\nname: diario\ndescription: Fa.\n---\n \n", "no instructions"),
    (b"---\nname: diario\ndescription: Fa.\n---\n\xe2\x80\x8b\n", "no instructions"),  # U+200B
    (b"---\nname: diario\ndescription: Fa\xe0\n---\nUno.", "not valid UTF-8"),
])
def test_a_malformed_file(tmp_path, data, problem):
    raw(tmp_path, data)
    assert refused(tmp_path) == f"skills/diario/SKILL.md: {problem}"


def test_a_resource_not_in_utf_8_is_an_error_naming_it(tmp_path):
    skill = write_skill(tmp_path, "diario", resources={"note.md": "x"})
    (skill / "resources" / "note.md").write_bytes("città".encode("latin-1"))
    assert refused(tmp_path) == "skills/diario/resources/note.md: not valid UTF-8"


def test_the_text_for_the_prompt_holds_names_and_descriptions_only(tmp_path):
    write_skill(tmp_path, "diario", description="Scrive il diario.", instructions="Chiedi tre cose.",
                resources={"domande.md": "Com'è andata?"})
    write_skill(tmp_path, "spesa", description="Fa la lista.", instructions="Chiedi per quanti.")
    skills = [read_skill("diario", tmp_path), read_skill("spesa", tmp_path)]
    heading, _, sentence, _, *lines = skills_text(skills).split("\n")
    assert heading == "## Skills" and "load_skill" in sentence
    assert lines == ["- diario: Scrive il diario.", "- spesa: Fa la lista."]
    assert with_skills("Sei IRIS.", skills) == "Sei IRIS.\n\n" + skills_text(skills)
    assert skills_text([]) == "" and with_skills("Sei IRIS.", []) == "Sei IRIS."
