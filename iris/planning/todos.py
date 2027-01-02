"""The Plan: the steps of a task, written by `write_todos` alone in `plan.md`, which the person can read.

The words of the file are Italian and are here, not with those of the page: programs without a page
write it too. Nothing of `iris.tools` is imported, which loads this module.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from iris.schemas.effect import FileChange
from iris.schemas.text import is_blank
from iris.schemas.tools import RiskLevel, ToolError, ToolSpec
from iris.workspace.workspace import (
    NameTaken,
    NotAFile,
    OutsideWorkspace,
    ThroughLink,
    Workspace,
    WorkspaceError,
)

if TYPE_CHECKING:
    from iris.tools.registry import Tool

PLAN = "plan.md"
MOST_STEPS = 20
MOST_OF_A_STEP = 200  # characters
_LARGEST = 1_000_000  # bytes of a plan.md whose first line is looked at
_HEAD = "# Piano di IRIS, aggiornato da lei a ogni passo"
_NOT_OURS = (
    f"the {PLAN} of the workspace was not written by write_todos: it is the person's, and is left as it is; "
    "they can rename it so that you can write your plan"
)


class Status(StrEnum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    DONE = "DONE"


@dataclass(frozen=True)
class Todo:
    text: str
    status: Status


_WRITTEN = {Status.PENDING: (" ", "da fare"), Status.IN_PROGRESS: (" ", "in corso"), Status.DONE: ("x", "fatto")}
_STATUS = {written: status for status, written in _WRITTEN.items()}
# The state is the last pair of brackets, so that any text reads back.
_LINE = re.compile(r"- \[([ x])\] (.+) \(([^()]+)\)")


def is_plan(path: str) -> bool:
    """Whether a write by this path would be one of the Plan, on any disk."""
    parts = Path(path).parts
    return len(parts) == 1 and _is_its_name(parts[0])


def takes_its_name(path: str) -> bool:
    """Whether a file made by this path would need a folder where the Plan is to be."""
    parts = Path(path).parts
    return len(parts) > 1 and _is_its_name(parts[0])


def _is_its_name(name: str) -> bool:
    # Some disks ignore capitals, and those of Windows drop the dots and spaces at the end of a name.
    return unicodedata.normalize("NFC", name).rstrip(" .").casefold() == PLAN


def as_text(todos: list[Todo]) -> str:
    lines = [_HEAD]
    for todo in todos:
        box, state = _WRITTEN[todo.status]
        lines.append(f"- [{box}] {todo.text} ({state})")
    return "\n".join(lines) + "\n"


def read_plan(text: str) -> list[Todo] | None:
    """The steps of a text written by `as_text`, also saved again by a Windows editor; else None."""
    lines = text.removeprefix("\ufeff").splitlines()
    if len(lines) < 2 or lines[0] != _HEAD:
        return None
    found = []
    for line in lines[1:]:
        match = _LINE.fullmatch(line)
        status = match and _STATUS.get((match[1], match[3]))
        if not status:
            return None
        found.append(Todo(match[2], status))
    return found


def _steps(given: Any) -> list[Todo]:
    """The steps of a list as a model gives it, or ToolError with why it is no Plan."""
    if not isinstance(given, list) or not 1 <= len(given) <= MOST_STEPS:
        raise ToolError(f"a plan holds from 1 to {MOST_STEPS} steps")
    found = []
    for number, step in enumerate(given, 1):
        text = step.get("text") if isinstance(step, dict) else None
        status = step.get("status") if isinstance(step, dict) else None
        if not isinstance(text, str) or status not in list(Status):
            raise ToolError(f"step {number}: it has a text and a status among {', '.join(Status)}")
        text = text.strip()
        if is_blank(text):
            raise ToolError(f"step {number}: its text is blank")
        if len(text.splitlines()) > 1:
            raise ToolError(f"step {number}: its text is on one line")
        if len(text) > MOST_OF_A_STEP:
            raise ToolError(f"step {number}: its text is at most {MOST_OF_A_STEP} characters")
        found.append(Todo(text, Status(status)))
    if sum(todo.status is Status.IN_PROGRESS for todo in found) > 1:
        raise ToolError("only one step may be IN_PROGRESS")
    return found


def todos_of(arguments: Any) -> list[Todo] | None:
    """The steps of the decoded arguments of a call, None when they are no Plan."""
    try:
        return _steps(arguments.get("todos") if isinstance(arguments, dict) else None)
    except ToolError:
        return None


SPEC = ToolSpec(
    "write_todos",
    "Writes your plan, the steps of the task you are on, in plan.md of the workspace, where the person reads it. "
    "Write it before the first action of a task of more than two, not for one or two. Keep one step IN_PROGRESS. "
    "Mark a step DONE only after the outcome of its action, in the same answer as the next action. "
    "Give the whole list every time: it takes the place of the plan. "
    "Always read plan.md again after a summary or a Restart.",
    {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": f"Every step in order, from 1 to {MOST_STEPS}.",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": f"One line of at most {MOST_OF_A_STEP} characters.",
                        },
                        "status": {"type": "string", "enum": [status.value for status in Status]},
                    },
                    "required": ["text", "status"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["todos"],
        "additionalProperties": False,
    },
    RiskLevel.SIDE_EFFECT,
)


def make(workspace: Workspace, on_file: Callable[[FileChange], None] | None = None) -> Tool:
    """`on_file` is told of the file as soon as it is written, so a Run cut short still tells it."""

    def write_todos(todos: list) -> str:
        steps = _steps(todos)
        data = as_text(steps).encode("utf-8")
        try:
            seen = workspace.look(PLAN)
            if seen is None:
                what, path = "created", workspace.create(PLAN, data)
            else:
                if seen.size > _LARGEST:
                    raise ToolError(_NOT_OURS)
                first = workspace.read(seen.path, _LARGEST).decode("utf-8-sig", "replace").splitlines()[:1]
                if first != [_HEAD]:
                    raise ToolError(_NOT_OURS)
                what, path = "changed", workspace.replace(seen, data)
        # What the Workspace says of these is for a file the model named: it cannot name another for the Plan.
        except (ThroughLink, NotAFile, OutsideWorkspace):
            raise ToolError(_NOT_OURS) from None
        except NameTaken:
            raise ToolError(
                f"a {PLAN} appeared in the workspace meanwhile, and nothing is replaced: call write_todos again"
            ) from None
        except WorkspaceError as error:
            raise ToolError(f"{PLAN}: {error}") from None
        if on_file is not None:
            on_file(FileChange(what, workspace.folder / path))
        done = sum(step.status is Status.DONE for step in steps)
        return json.dumps({what: path, "steps": len(steps), "done": done})

    return write_todos
