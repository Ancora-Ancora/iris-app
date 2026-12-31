"""What a call will do: resolved once, then checked, shown, approved and run as that one object."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Shown:
    """What a person is shown of a call, and the only part of it that is saved.

    Keys and neutral values, never words for the person nor a path of this computer: `size` is a
    number of bytes, `modified` is ISO 8601.
    """

    action: str
    facts: tuple[tuple[str, str], ...] = ()
    text: str | None = None


@dataclass(frozen=True)
class Effect:
    """What a call will do. `shown` makes the call critical."""

    run: Callable[[], str]  # what happens without a yes: it never destroys
    shown: Shown | None = None
    approved: Callable[[], str] | None = None  # what a yes runs; `run` when left out
    place: Path | None = None  # the full path, for the terminal only


@dataclass(frozen=True)
class FileChange:
    """What a Tool did to a file of the Workspace, told as soon as it is done."""

    what: Literal["created", "replaced", "changed", "deleted"]
    path: Path  # the full path
