"""Skills in the form of the Agent Skills standard: read whole, as text, and told in the prompt.

Nothing a Skill holds is run, and the keys of the standard that ask for more than text are ignored.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from iris.config import ConfigError
from iris.schemas.text import is_blank

_MAX_NAME = 64
_MAX_DESCRIPTION = 1024
_HOW = "Load a skill with load_skill before starting a task it serves, and not otherwise."


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    resources: Mapping[str, str]  # whole text by file name, sorted


def _visible(folder: Path) -> list[Path]:
    """What is directly in `folder`: no link, nothing hidden, no two names that differ only by case."""
    try:
        with os.scandir(folder) as found:
            entries = [entry for entry in found if not entry.is_symlink() and not entry.name.startswith(".")]
    except (FileNotFoundError, NotADirectoryError):
        return []
    folded = [entry.name.casefold() for entry in entries]
    return sorted(folder / entry.name for entry in entries if folded.count(entry.name.casefold()) == 1)


def _plain_file(path: Path) -> bool:
    # os.path answers False, and does not raise, for what cannot be looked into.
    return os.path.isfile(path) and not os.path.islink(path)


def skill_names(folder: Path) -> list[str]:
    """The Skills there are in `folder`, whether or not their files can be read."""
    return [
        path.name for path in _visible(folder)
        if path.name != "__pycache__" and _plain_file(path / "SKILL.md")
    ]


def _refused(where: str, problem: str) -> ConfigError:
    # A file name may hold a line break, and an error is one line.
    return ConfigError(f"{where if where.isprintable() else repr(where)}: {problem}")


def _text(path: Path, where: str) -> str:
    try:
        # utf-8-sig: an editor may leave a BOM.
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise _refused(where, "not valid UTF-8") from None
    except OSError as exc:
        raise _refused(where, f"cannot be read: {exc.strerror or exc}") from None


def _front_matter(text: str, where: str) -> tuple[dict, str]:
    lines = text.split("\n")
    fences = [index for index, line in enumerate(lines) if line.rstrip() == "---"]
    if not fences or fences[0] != 0:
        raise _refused(where, "does not open with a line ---")
    if len(fences) < 2:
        raise _refused(where, "no line --- closes the front matter")
    end = fences[1]
    try:
        values = yaml.safe_load("\n".join(lines[1:end]))
    except Exception as exc:  # beyond YAMLError, safe_load lets ValueError, KeyError and others out
        reason = " ".join(str(exc).split()) or type(exc).__name__
        raise _refused(where, f"front matter: not valid YAML: {reason}") from None
    if not isinstance(values, dict):
        raise _refused(where, "front matter: not a mapping")
    return values, "\n".join(lines[end + 1:]).strip()


def read_skill(name: str, folder: Path) -> Skill:
    where = f"skills/{name}/SKILL.md"
    try:
        # Before any path is made of it: a name must not lead out of the folder.
        there = name in skill_names(folder)
    except OSError as exc:
        raise _refused(where, f"cannot be read: {exc.strerror or exc}") from None
    if not there:
        raise _refused(where, "no such skill")
    values, instructions = _front_matter(_text(folder / name / "SKILL.md", where), where)

    def string(key: str) -> str:
        if key not in values:
            raise _refused(where, f"{key}: missing")
        if not isinstance(values[key], str):
            raise _refused(where, f"{key}: not a string")
        return values[key]

    if string("name") != name:
        raise _refused(where, "name: not the name of its folder")
    if len(name) > _MAX_NAME:
        raise _refused(where, f"name: longer than {_MAX_NAME} characters")
    description = " ".join(string("description").split())
    if is_blank(description):
        raise _refused(where, "description: blank")
    if len(description) > _MAX_DESCRIPTION:
        raise _refused(where, f"description: longer than {_MAX_DESCRIPTION} characters")
    if is_blank(instructions):
        raise _refused(where, "no instructions")
    return Skill(name, description, instructions, _resources(folder / name / "resources", name))


def _resources(folder: Path, name: str) -> dict[str, str]:
    if os.path.islink(folder):
        return {}
    try:
        paths = [path for path in _visible(folder) if _plain_file(path)]
    except OSError as exc:
        raise _refused(f"skills/{name}/resources", f"cannot be read: {exc.strerror or exc}") from None
    return {path.name: _text(path, f"skills/{name}/resources/{path.name}") for path in paths}


def skills_text(skills: Sequence[Skill]) -> str:
    """What the model reads of the Skills before loading one; nothing when there are none."""
    if not skills:
        return ""
    listed = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills)
    return f"## Skills\n\n{_HOW}\n\n{listed}"


def with_skills(identity: str, skills: Sequence[Skill]) -> str:
    return f"{identity}\n\n{skills_text(skills)}" if skills else identity
