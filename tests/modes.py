"""Files of Modes and folders of Skills made by the tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path


def write_mode(
    folder: Path,
    name: str,
    *,
    identity: str,
    skills: Sequence[str] = (),
    tools: Sequence[str] = (),
) -> Path:
    # A JSON string or list of strings reads the same in TOML.
    values = {"identity": identity, "skills": list(skills), "tools": list(tools)}
    path = folder / f"{name}.toml"
    text = "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in values.items())
    path.write_text(text, encoding="utf-8")
    return path


def write_skill(
    folder: Path,
    name: str,
    *,
    description: str = "Fa una cosa.",
    instructions: str = "Passo uno.",
    resources: Mapping[str, str] = {},
    front: str | None = None,
) -> Path:
    """The folder of the Skill; `front` is what stands between the two `---` lines."""
    if front is None:
        front = f"name: {json.dumps(name)}\ndescription: {json.dumps(description, ensure_ascii=False)}"
    skill = folder / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\n{front}\n---\n\n{instructions}\n", encoding="utf-8")
    for file, text in resources.items():
        (skill / "resources").mkdir(exist_ok=True)
        (skill / "resources" / file).write_text(text, encoding="utf-8")
    return skill
