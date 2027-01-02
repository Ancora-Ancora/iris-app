"""The two Modes that ship, and their Skills, read as IRIS reads them."""

import re
import tomllib
from dataclasses import replace

import pytest

from iris.config import MODES_FOLDER, PROJECT_ROOT, SKILLS_FOLDER, load_settings
from iris.harness.tokens import estimate
from iris.modes import list_modes, open_mode
from iris.skills import read_skill, skill_names
from iris.mock_backend.store import Store
from iris.schemas.tools import RiskLevel
from iris.tools import KNOWN_TOOLS, build_registry, load_skill, read_archive
from iris.workspace.workspace import Workspace

MODES = {
    "personal": ("SOUL.md", ["journal", "shopping-list"]),
    "professional": ("SOUL.professional.md", ["meeting-notes", "document-brief"]),
}
REQUESTS = {
    "journal": "scrivi il diario di oggi",
    "shopping-list": "fammi la lista della spesa per il risotto per quattro",
    "meeting-notes": "sistema gli appunti della riunione",
    "document-brief": "fammi una sintesi di questo documento",
}
TOOL_NAME = re.compile(r"`([a-z]+_[a-z_]+)`")


@pytest.fixture
def settings(tmp_path):
    return replace(load_settings(environ={}, env_file=tmp_path / "no.env"), identity_path=None)


def skill(name):
    return read_skill(name, SKILLS_FOLDER)


def whole_text(name):
    """All that a Skill can tell the model."""
    read = skill(name)
    return "\n".join((read.description, read.instructions, *read.resources.values()))


@pytest.mark.parametrize("name", MODES)
def test_a_mode_that_ships_can_start(settings, name):
    identity, skills = MODES[name]
    mode = open_mode(settings, name)
    assert mode.prompt.startswith((PROJECT_ROOT / identity).read_text(encoding="utf-8").strip())
    assert [each.name for each in mode.skills] == skills
    assert mode.tools == KNOWN_TOOLS


def test_no_other_mode_or_skill_ships(settings):
    assert set(list_modes(settings)) == set(MODES)
    assert skill_names(SKILLS_FOLDER) == sorted(REQUESTS)


def test_personal_is_the_default_mode(settings):
    assert open_mode(settings).name == "personal"


FILE_TOOLS = {
    "ls": RiskLevel.READ_ONLY,
    "glob": RiskLevel.READ_ONLY,
    "grep": RiskLevel.READ_ONLY,
    "read_file": RiskLevel.READ_ONLY,
    "write_file": RiskLevel.SIDE_EFFECT,
    "edit_file": RiskLevel.SIDE_EFFECT,
    "delete_file": RiskLevel.CRITICAL,
}


@pytest.mark.parametrize("name", MODES)
def test_both_modes_offer_the_file_tools_with_their_risk(settings, tmp_path, name):
    workspace = Workspace.for_user("a", root=tmp_path)
    registry = open_mode(settings, name).equip(build_registry(Store(), workspace=workspace))

    offered = {spec.name: spec.risk for spec in registry.specs()}

    assert {tool: offered.get(tool) for tool in FILE_TOOLS} == FILE_TOOLS
    assert offered["write_todos"] is RiskLevel.SIDE_EFFECT


@pytest.mark.parametrize("name", MODES)
def test_the_file_of_a_mode_opens_by_saying_what_each_key_means(name):
    text = (MODES_FOLDER / f"{name}.toml").read_text(encoding="utf-8")
    opening = text[: re.search(r"^[^#\n]", text, re.M).start()]
    for key in tomllib.loads(text):
        assert re.search(rf"^# {key}:", opening, re.M), key


@pytest.mark.parametrize("name", REQUESTS)
def test_a_description_quotes_a_request_in_italian(name):
    assert f'"{REQUESTS[name]}"' in skill(name).description


@pytest.mark.parametrize("name", REQUESTS)
def test_a_skill_names_only_tools_that_exist(name):
    named = set(TOOL_NAME.findall(whole_text(name)))
    assert named
    assert named <= KNOWN_TOOLS | {read_archive.SPEC.name, load_skill.NAME}


@pytest.mark.parametrize("name", REQUESTS)
def test_a_skill_that_ships_stays_whole_in_the_context(settings, name):
    read = skill(name)
    load = load_skill.make([read])
    given = {"instructions": load(name)} | {file: load(name, file) for file in read.resources}
    sizes = {what: estimate(text) for what, text in given.items()}
    assert max(sizes.values()) <= settings.max_tool_result_tokens, sizes


def test_the_resources_are_named_where_they_are_needed():
    resources = {(name, file) for name in REQUESTS for file in skill(name).resources}
    assert resources
    for name, file in resources:
        assert f"`{file}`" in skill(name).instructions, (name, file)


def test_a_follow_up_is_a_draft_before_it_is_proposed_for_sending():
    text = " ".join(skill("meeting-notes").instructions.split())
    assert "Show the whole draft in your answer before proposing to send it" in text
    assert text.index("Show the whole draft") < text.index("`send_message`")


def test_a_follow_up_is_sent_as_it_was_shown():
    read = skill("meeting-notes")
    text = " ".join(read.instructions.split())
    assert "Everyone gets the same text" in text
    assert text.index("show every version whole") < text.index("`send_message`")
    assert "theirs first" not in read.resources["follow-up.md"]


def test_a_skill_asks_for_no_markup_that_is_not_drawn():
    """The page and the terminal show an answer as it is written."""
    notes = " ".join(skill("meeting-notes").instructions.split())
    assert "Actions, one line each: `<owner>: <action>, by <date>`, no table." in notes
    assert "in a table" not in notes
    assert "**" not in skill("shopping-list").resources["departments.md"]


def test_the_markers_of_the_test_identities_do_not_ship():
    shipped = [*PROJECT_ROOT.glob("SOUL*.md"), *MODES_FOLDER.glob("*.toml"), *_skill_files()]
    for path in shipped:
        text = path.read_text(encoding="utf-8")
        assert "PERSONALE" not in text and "UFFICIO" not in text, path


def _skill_files():
    return {path for name in skill_names(SKILLS_FOLDER) for path in (SKILLS_FOLDER / name).rglob("*") if path.is_file()}


def test_every_file_of_the_skills_is_packaged():
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = project["tool"]["setuptools"]["package-data"]["iris.skills"]
    packaged = {path for pattern in patterns for path in SKILLS_FOLDER.glob(pattern)}
    files = _skill_files()
    assert files
    assert files <= packaged
