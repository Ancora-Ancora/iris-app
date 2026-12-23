"""Effects on the store and on the memory, as the commands print them."""

import sys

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


def print_effects(before: dict, after: dict, *, kept: bool = False) -> None:
    lines = effect_lines(before, after)
    if not lines:
        print("[no effects]", file=sys.stderr)
        return
    where = "kept on this computer" if kept else "not kept"
    print(f"[effects, simulated and {where}]", file=sys.stderr)
    for line in lines:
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
