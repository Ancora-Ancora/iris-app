"""The one place that turns the name of a Mode into the prompt, the Skills and the Tools.

A Mode is read whole and at once: one in hand is valid, and later edits of its files do not reach it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from iris import config
from iris.config import DEFAULT_MODE, ConfigError, Settings
from iris.config.profiles import Profile, load_profile, mode_names
from iris.harness.problems import one_line
from iris.harness.prompt_loader import load_system_prompt
from iris.skills import Skill, read_skill, skill_names, with_skills
from iris.tools import KNOWN_TOOLS, load_skill, read_archive
from iris.tools.registry import ToolRegistry


@dataclass(frozen=True)
class Mode:
    name: str
    identity_label: str
    prompt: str  # the Identity, then the names of the Skills
    tools: frozenset[str]
    skills: tuple[Skill, ...] = ()

    def equip(self, registry: ToolRegistry) -> ToolRegistry:
        """A registry with the Tools of the Mode among those of `registry`, which stays as it is."""
        # A copy: load_skill is added to it, offered or not, so that its risk is always known.
        whole = registry.only(spec.name for spec in registry.specs())
        whole.register(load_skill.SPEC, load_skill.make(self.skills))
        offered = self.tools | {read_archive.SPEC.name}
        return whole.only(offered | {load_skill.NAME} if self.skills else offered)


def open_mode(settings: Settings, name: str | None = None, *, skills: bool = True) -> Mode:
    """The Mode named, else the configured one; `skills=False` where they cannot be loaded."""
    if name is None:
        name = settings.mode or DEFAULT_MODE
    profile = load_profile(name, settings.modes_path)
    where = f"{settings.modes_path.name}/{name}.toml"
    _check_names(settings, profile, where)
    enabled = (
        tuple(read_skill(skill, settings.skills_path) for skill in profile.enabled_skills)
        if skills
        else ()
    )
    identity, label = _identity(settings, profile, where)
    return Mode(name, label, with_skills(identity, enabled), frozenset(profile.enabled_tools), enabled)


def list_modes(settings: Settings) -> dict[str, Mode | ConfigError]:
    """Every Mode there is, by name; a broken one is its error and hides no other."""
    found: dict[str, Mode | ConfigError] = {}
    for name in mode_names(settings.modes_path):
        try:
            found[name] = open_mode(settings, name)
        except ConfigError as error:
            found[name] = error
    return found


def _check_names(settings: Settings, profile: Profile, where: str) -> None:
    try:
        there = skill_names(settings.skills_path)
    except OSError as exc:
        raise _refused(f"{where}: skills: cannot be looked for: {exc.strerror or exc}") from None
    for key, listed, known, kind in (
        ("skills", profile.enabled_skills, there, "skill"),
        ("tools", profile.enabled_tools, sorted(KNOWN_TOOLS), "tool"),
    ):
        for name in listed:
            if name not in known:
                there_are = ", ".join(known) or "none"
                raise _refused(f"{where}: {key}: no {kind} named {name}: there are {there_are}")


def _identity(settings: Settings, profile: Profile, where: str) -> tuple[str, str]:
    """The text of the Identity and what it is called; a configured one replaces that of the Mode."""
    own = settings.identity_path
    path: Path = config.PROJECT_ROOT / profile.identity_path if own is None else own
    try:
        text = load_system_prompt(str(path))
    except (OSError, ValueError) as exc:  # ValueError also for a NUL in the path
        raise _refused(f"{where}: identity: {exc}" if own is None else str(exc)) from None
    return text, profile.identity_path if own is None else str(own)


def _refused(problem: str) -> ConfigError:
    # A name or a path may hold a line break, and an error is one line.
    return ConfigError(one_line(problem))
