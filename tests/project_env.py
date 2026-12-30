"""The .env of the project holds the developer's keys: no test but a live one may read it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from iris import config


def ignore(put: Callable[[object, str, object], None] = setattr) -> None:
    """Make `iris.config` read the .env of the project as empty, and every other file as before."""
    read = config.parse_env_file

    def parse_env_file(path: Path) -> dict[str, str]:
        if path.resolve() == (config.PROJECT_ROOT / ".env").resolve():
            return {}
        return read(path)

    put(config, "parse_env_file", parse_env_file)
