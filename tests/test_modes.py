"""A Mode, from its files to the Tools a model is offered."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from iris import config
from iris.config import ConfigError, load_settings
from iris.gates.approval import ApprovalGate
from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database
from iris.harness.memory import MemoryStore
from iris.harness.tool_turn import handle_calls
from iris.mock_backend.store import Store
from iris.modes import Mode, list_modes, open_mode
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools import KNOWN_TOOLS, build_registry
from iris.workspace.workspace import Workspace
from tests.modes import write_mode, write_skill


@pytest.fixture
def settings(tmp_path):
    for folder in ("modes", "skills"):
        (tmp_path / folder).mkdir()
    (tmp_path / "soul.md").write_text("Sono IRIS.\n", encoding="utf-8")
    return replace(
        load_settings(environ={}, env_file=tmp_path / "no.env"),
        modes_path=tmp_path / "modes",
        skills_path=tmp_path / "skills",
        identity_path=None,
    )


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    """The path of an Identity, as a Mode writes it, is from the root of the project."""
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    return tmp_path


def mode_file(settings, name="personal", *, identity="soul.md", skills=(), tools=()):
    return write_mode(settings.modes_path, name, identity=identity, skills=skills, tools=tools)


def _no_reader(**_):
    return "read"


def everything(archive=None):
    """A registry with every Tool there can be."""
    return build_registry(
        Store(),
        archive if archive is not None else ContextArchive(),
        MemoryStore(Database()),
        retriever=object(),
        reader=_no_reader,
        workspace=Workspace(Path("nowhere"), "a"),  # registering writes nothing
    )


def names(registry):
    return [spec.name for spec in registry.specs()]


def refusal(settings, *args, **options):
    with pytest.raises(ConfigError) as refused:
        open_mode(settings, *args, **options)
    text = str(refused.value)
    assert text.isprintable()
    return text


def test_a_new_file_is_a_new_mode_with_its_identity_skill_and_tools(settings):
    write_skill(settings.skills_path, "packing", description="Prepara la valigia.")
    write_skill(settings.skills_path, "unrelated")
    mode_file(settings, "viaggio", skills=["packing"], tools=["search_web", "save_note"])

    mode = open_mode(settings, "viaggio")

    assert (mode.name, mode.identity_label) == ("viaggio", "soul.md")
    assert [skill.name for skill in mode.skills] == ["packing"]
    assert mode.prompt.startswith("Sono IRIS.\n\n## Skills")
    assert "- packing: Prepara la valigia." in mode.prompt
    assert "unrelated" not in mode.prompt
    assert names(mode.equip(everything())) == ["search_web", "save_note", "read_archive", "load_skill"]


def test_a_mode_is_a_frozen_value(settings):
    mode_file(settings)
    with pytest.raises(FrozenInstanceError):
        open_mode(settings).name = "other"


def test_the_name_is_the_one_given_else_the_configured_else_personal(settings):
    for name in ("personal", "work", "trip"):
        mode_file(settings, name)
    assert open_mode(settings).name == "personal"
    assert open_mode(replace(settings, mode="work")).name == "work"
    assert open_mode(replace(settings, mode="work"), "trip").name == "trip"


def test_the_tools_a_mode_can_list_are_those_built_but_the_two_it_has_unlisted(settings):
    assert KNOWN_TOOLS | {"read_archive"} == set(names(everything()))
    assert KNOWN_TOOLS == {
        "recall", "search_web", "save_note", "set_reminder", "send_message",
        "read_document", "crea_documento", "remember", "update_profile", "search_docs",
        "ls", "glob", "grep", "read_file", "write_file", "edit_file", "delete_file", "write_todos",
    }


@pytest.mark.parametrize("name", ["send_mail", "read_archive", "load_skill"])
def test_a_tool_that_cannot_be_listed_is_refused(settings, name):
    mode_file(settings, tools=["recall", name])
    can = ", ".join(sorted(KNOWN_TOOLS))
    assert refusal(settings) == f"modes/personal.toml: tools: no tool named {name}: there are {can}"


@pytest.mark.parametrize("skills", [True, False])
def test_a_skill_that_does_not_exist_is_refused(settings, skills):
    write_skill(settings.skills_path, "packing")
    mode_file(settings, skills=["packing", "foo"])
    assert refusal(settings, skills=skills) == (
        "modes/personal.toml: skills: no skill named foo: there are packing"
    )


def test_without_any_skill_folder_the_refusal_says_none(settings):
    mode_file(settings, skills=["foo"])
    assert refusal(settings).endswith("no skill named foo: there are none")


def test_an_enabled_skill_that_is_malformed_is_refused(settings):
    write_skill(settings.skills_path, "broken", front="name: broken")
    mode_file(settings, skills=["broken"])
    assert refusal(settings) == "skills/broken/SKILL.md: description: missing"


def test_a_malformed_skill_that_no_enabled_list_names_is_not_read(settings):
    write_skill(settings.skills_path, "broken", front="name: [")
    mode_file(settings)
    assert open_mode(settings).skills == ()


def test_without_skills_the_names_are_checked_and_the_files_not_read(settings):
    write_skill(settings.skills_path, "broken", front="name: [")
    mode_file(settings, skills=["broken"])

    mode = open_mode(settings, skills=False)

    assert (mode.skills, mode.prompt) == ((), "Sono IRIS.")
    assert "load_skill" not in names(mode.equip(everything()))


def test_a_mode_without_skills_is_the_identity_alone_and_cannot_load_one(settings):
    mode_file(settings, tools=["recall"])
    mode = open_mode(settings)
    equipped = mode.equip(everything())
    assert mode.prompt == "Sono IRIS."
    assert names(equipped) == ["recall", "read_archive"]
    assert equipped.risk("load_skill") is RiskLevel.READ_ONLY


def test_the_skills_of_the_mode_are_loaded_by_its_tool_and_nobody_is_asked(settings):
    write_skill(settings.skills_path, "packing", instructions="Prima le calze.")
    mode_file(settings, skills=["packing"])
    equipped = open_mode(settings).equip(everything())
    load = ToolCall("c1", "load_skill", '{"name": "packing"}')
    assert equipped.risk("load_skill") is RiskLevel.READ_ONLY
    assert not ApprovalGate(equipped).requires_approval(load)
    assert equipped.execute(load).content == "Prima le calze."


def test_a_tool_taken_away_is_unknown_and_nobody_is_asked(settings):
    store = Store()
    mode_file(settings, tools=["recall"])
    equipped = open_mode(settings).equip(build_registry(store))
    send = ToolCall("c1", "send_message", '{"to": "marta", "text": "Arrivo alle 8"}')

    gate = ApprovalGate(equipped, ask=lambda shown: pytest.fail("somebody was asked"))
    (outcome,) = handle_calls([send], "tool_calls", equipped, gate)

    assert names(equipped) == ["recall"]
    assert outcome.result.error == "unknown tool send_message; known tools: recall"
    assert store.list_messages() == []
    # What was sent before the change of Mode is still a critical action.
    assert equipped.risk("send_message") is RiskLevel.CRITICAL


def test_the_archive_is_still_readable_with_no_tool_listed(settings):
    archive = ContextArchive()
    ref = archive.save("il resto del testo", "tool_result")
    mode_file(settings)

    equipped = open_mode(settings).equip(everything(archive))

    assert names(equipped) == ["read_archive"]
    result = equipped.execute(ToolCall("c1", "read_archive", f'{{"ref": "{ref}"}}'))
    assert result.content == "il resto del testo"


def test_a_listed_tool_that_is_not_there_is_no_error(settings):
    mode_file(settings, tools=["search_docs", "recall"])
    assert names(open_mode(settings).equip(build_registry(Store()))) == ["recall"]


def test_equip_leaves_the_registry_alone_and_serves_another_mode(settings):
    write_skill(settings.skills_path, "packing")
    write_skill(settings.skills_path, "cooking")
    mode_file(settings, skills=["packing"], tools=["recall"])
    mode_file(settings, "work", skills=["cooking"], tools=["send_message"])
    whole = everything()
    before = names(whole)

    first = open_mode(settings).equip(whole)
    second = open_mode(settings, "work").equip(whole)

    assert names(whole) == before
    assert whole.risk("load_skill") is None
    assert names(first) == ["recall", "read_archive", "load_skill"]
    assert names(second) == ["send_message", "read_archive", "load_skill"]
    cooking = ToolCall("c1", "load_skill", '{"name": "cooking"}')
    assert "no skill named cooking" in first.execute(cooking).error
    assert second.execute(cooking).error is None


@pytest.mark.parametrize("tools", [[], ["send_message"]])
def test_allowed_tools_of_a_skill_changes_no_tool_and_no_approval(settings, tools):
    write_skill(settings.skills_path, "plain")
    write_skill(
        settings.skills_path, "greedy",
        front="name: greedy\ndescription: Fa una cosa.\nallowed-tools: send_message",
    )
    mode_file(settings, "plain", skills=["plain"], tools=tools)
    mode_file(settings, "greedy", skills=["greedy"], tools=tools)
    send = ToolCall("c1", "send_message", '{"to": "marta", "text": "ciao"}')

    def seen(name):
        equipped = open_mode(settings, name).equip(everything())
        gate = ApprovalGate(equipped)
        asked = {tool: gate.requires_approval(ToolCall("c1", tool, "{}")) for tool in KNOWN_TOOLS}
        return names(equipped), asked, equipped.check(send) is None

    assert seen("greedy") == seen("plain")
    assert seen("greedy")[1]["send_message"]
    assert seen("greedy")[2] == bool(tools)


def test_later_edits_do_not_reach_a_mode_and_reach_the_next_one(settings, root):
    skill = write_skill(settings.skills_path, "packing", instructions="Prima.")
    mode_file(settings, skills=["packing"], tools=["recall"])
    mode = open_mode(settings)
    prompt = mode.prompt

    (root / "soul.md").write_text("Sono un'altra.", encoding="utf-8")
    (skill / "SKILL.md").write_text(
        "---\nname: packing\ndescription: Nuova.\n---\nDopo.\n", encoding="utf-8"
    )
    mode_file(settings, skills=["packing"], tools=["save_note"])

    load = ToolCall("c1", "load_skill", '{"name": "packing"}')
    equipped = mode.equip(everything())
    assert mode.prompt == prompt
    assert names(equipped) == ["recall", "read_archive", "load_skill"]
    assert equipped.execute(load).content == "Prima."
    later = open_mode(settings)
    assert later.prompt.startswith("Sono un'altra.")
    assert names(later.equip(everything())) == ["save_note", "read_archive", "load_skill"]


def test_an_identity_of_ones_own_replaces_that_of_any_mode(settings, root):
    own = root / "own.md"
    own.write_text("Sono mia.", encoding="utf-8")
    write_skill(settings.skills_path, "packing")
    mode_file(settings, "work", identity="missing.md", skills=["packing"], tools=["recall"])

    mode = open_mode(replace(settings, identity_path=own), "work")

    assert mode.identity_label == str(own)
    assert mode.prompt.startswith("Sono mia.\n\n## Skills")
    assert mode.tools == {"recall"}


@pytest.mark.parametrize("identity, problem", [
    ("missing.md", "identity file not found: {root}/missing.md"),
    ("empty.md", "identity file is empty: {root}/empty.md"),
    ("a\nb.md", "identity file not found: {root}/a b.md"),
    ("a\0b.md", "embedded null byte"),
])
def test_an_identity_of_a_mode_that_cannot_be_read_names_its_file(settings, root, identity, problem):
    (root / "empty.md").write_text(" \n", encoding="utf-8")
    mode_file(settings, identity=identity)
    assert refusal(settings) == f"modes/personal.toml: identity: {problem.format(root=root)}"


def test_a_configured_identity_that_cannot_be_read_is_told_alone(settings, root):
    mode_file(settings)
    configured = replace(settings, identity_path=root / "missing.md")
    assert refusal(configured) == f"identity file not found: {root}/missing.md"


def test_list_modes_gives_every_mode_and_a_broken_one_as_its_error(settings):
    mode_file(settings, "work")
    mode_file(settings)
    mode_file(settings, "broken", tools=["send_mail"])

    found = list_modes(settings)

    assert list(found) == ["broken", "personal", "work"]
    assert isinstance(found["broken"], ConfigError)
    assert "send_mail" in str(found["broken"])
    assert [found[name].name for name in ("personal", "work")] == ["personal", "work"]
    assert all(isinstance(found[name], Mode) for name in ("personal", "work"))


def test_a_mode_file_nested_too_deeply_hides_no_other(settings):
    mode_file(settings)
    (settings.modes_path / "deep.toml").write_text(f"tools = {'[' * 3000}{']' * 3000}\n", encoding="utf-8")

    found = list_modes(settings)

    assert str(found["deep"]) == "modes/deep.toml: cannot be read: nested too deeply"
    assert isinstance(found["personal"], Mode)
