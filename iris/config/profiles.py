"""A Mode as its file says it: which Identity, which Skills, which Tools, and nothing else."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from iris import config
from iris.config import ConfigError

_NAME = re.compile(r"[a-z0-9-]+")
_KEYS = ("identity", "skills", "tools")


@dataclass(frozen=True)
class Profile:
    name: str
    identity_path: str  # as written in the file, from the root of the project
    enabled_skills: tuple[str, ...]
    enabled_tools: tuple[str, ...]


def mode_names(folder: Path) -> list[str]:
    """The Modes there are in `folder`, whether or not their files can be read."""
    return sorted(path.stem for path in folder.glob("*.toml") if _NAME.fullmatch(path.stem))


def load_profile(name: str, folder: Path | None = None) -> Profile:
    # Before any path is made of it: a name must not lead out of the folder.
    if not _NAME.fullmatch(name):
        raise ConfigError(f"a mode is named with lowercase letters, digits and hyphens, not {name!r}")
    folder = config.MODES_FOLDER if folder is None else folder
    path = folder / f"{name}.toml"
    shown = f"{folder.name}/{path.name}"
    try:
        # utf-8-sig: an editor may leave a BOM, which tomllib refuses.
        values = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        there = ", ".join(mode_names(folder)) or "none"
        raise ConfigError(f"no mode is named {name}: there are {there}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{shown}: not valid UTF-8") from None
    except OSError as exc:
        raise ConfigError(f"{shown}: cannot be read: {exc.strerror or exc}") from None
    except ValueError as exc:  # TOMLDecodeError, and a number too long to convert
        raise ConfigError(f"{shown}: not valid TOML: {exc}") from None
    except RecursionError:  # arrays or tables inside one another, thousands deep
        raise ConfigError(f"{shown}: cannot be read: nested too deeply") from None

    def refused(key: str, problem: str) -> ConfigError:
        # A quoted key may hold a line break, and an error is one line.
        return ConfigError(f"{shown}: {key if key.isprintable() else repr(key)}: {problem}")

    for key in values:
        if key not in _KEYS:
            raise refused(key, "unknown key")
    for key in _KEYS:
        if key not in values:
            raise refused(key, "missing key")

    def names(key: str) -> tuple[str, ...]:
        value = values[key]
        if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
            raise refused(key, "not a list of names")
        for index, item in enumerate(value):
            if item in value[:index]:
                raise refused(key, f"{item!r} is listed twice")
        return tuple(value)

    identity = values["identity"]
    if not isinstance(identity, str) or not identity.strip():
        raise refused("identity", "not a path")
    return Profile(name, identity, names("skills"), names("tools"))
