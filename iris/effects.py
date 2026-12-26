"""Effects on the store and on the memory, as the commands print them."""

import sys
from collections.abc import Sequence
from pathlib import Path

from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.schemas.run import Turn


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


def print_effects(before: dict, after: dict, *, kept: bool = False, documents: Sequence[Path] = ()) -> None:
    """The simulated effects and, apart, the documents created, which are real files."""
    lines = effect_lines(before, after)
    if lines:
        where = "kept on this computer" if kept else "not kept"
        print(f"[effects, simulated and {where}]", file=sys.stderr)
        for line in lines:
            print(f"  {line}", file=sys.stderr)
    elif not documents:
        print("[no effects]", file=sys.stderr)
    print_documents(documents)


def print_documents(documents: Sequence[Path]) -> None:
    if not documents:
        return
    print("[documents created, real files on this computer]", file=sys.stderr)
    for path in documents:
        print(f"  {one_line(str(path))}", file=sys.stderr)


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
