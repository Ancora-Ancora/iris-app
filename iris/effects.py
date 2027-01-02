"""Effects on the store and on the memory, as the commands print them."""

import sys
from collections.abc import Sequence
from pathlib import Path

from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.schemas.effect import FileChange
from iris.schemas.run import Turn
from iris.schemas.text import visible_only


def effect_lines(before: dict, after: dict) -> list[str]:
    def added(kind: str) -> list:
        return [item for item in after.get(kind, []) if item not in before.get(kind, [])]

    lines = [f"note {n['id']}: {n['content']}" for n in added("notes")]
    lines += [f"reminder {r['id']}: {r['text']}, due {r['due_at']}" for r in added("reminders")]
    lines += [
        f"message {m['id']} to {m['name']}, {m['channel']}, {m['address']}: {m['text']}"
        for m in added("messages")
    ]
    lines += [f"memory ({m['kind']}): {m['content']}" for m in added("memories")]
    lines += [f"profile, {line}" for line in added("profile")]
    return [one_line(line) for line in lines]


def print_effects(before: dict, after: dict, *, kept: bool = False, files: Sequence[FileChange] = ()) -> None:
    """The simulated effects and, apart, what was done to the files, which are real."""
    lines = effect_lines(before, after)
    if lines:
        where = "kept on this computer" if kept else "not kept"
        print(f"[effects, simulated and {where}]", file=sys.stderr)
        for line in lines:
            print(f"  {line}", file=sys.stderr)
    elif not files:
        print("[no effects]", file=sys.stderr)
    print_files(files)


def path_shown(path: Path) -> str:
    """On one line and harmless, but otherwise as it is: the person copies it to open the file."""
    return visible_only(str(path)).replace("\n", " ").replace("\t", " ")


def file_lines(files: Sequence[FileChange]) -> list[str]:
    """One line for each file, in the order of its first change, with everything that was done to it."""
    done: dict[Path, list[str]] = {}
    for change in files:
        what = done.setdefault(change.path, [])
        if change.what not in what:
            what.append(change.what)
    return [f"{path_shown(path)}: {_listed(what)}" for path, what in done.items()]


def _listed(words: list[str]) -> str:
    *first, last = words
    return f"{', '.join(first)} and {last}" if first else last


def print_files(files: Sequence[FileChange]) -> None:
    if not files:
        return
    print("[files of the workspace, real files on this computer]", file=sys.stderr)
    for line in file_lines(files):
        print(f"  {line}", file=sys.stderr)


def turn_line(turn: Turn) -> str:
    """One line for a Turn: `turn N: answer`, or each call with its status."""
    if not turn.proposed_calls:
        return f"turn {turn.index}: answer"
    results = {r.call_id: r for r in turn.results}
    parts = []
    for call in turn.proposed_calls:
        result = results.get(call.id)
        status = "not run" if result is None else Outcome(call, result).status
        parts.append(f"{one_line(call.name)} {status}")
    return f"turn {turn.index}: " + ", ".join(parts)
