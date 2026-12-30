"""Files of Modes made by the tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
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
