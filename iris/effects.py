"""Effects on the Mock store, as the demo commands print them."""

import sys

from iris.harness.problems import one_line


def effect_lines(before: dict, after: dict) -> list[str]:
    def added(kind: str) -> list[dict]:
        return [item for item in after[kind] if item not in before[kind]]

    lines = [f"note {n['id']}: {n['content']}" for n in added("notes")]
    lines += [f"reminder {r['id']}: {r['text']}, due {r['due_at']}" for r in added("reminders")]
    lines += [
        f"message {m['id']} to {m['name']}, {m['channel']}, {m['address']}: {m['text']}"
        for m in added("messages")
    ]
    return [one_line(line) for line in lines]


def print_effects(before: dict, after: dict) -> None:
    lines = effect_lines(before, after)
    if not lines:
        print("[no effects]", file=sys.stderr)
        return
    print("[effects, simulated and not kept]", file=sys.stderr)
    for line in lines:
        print(f"  {line}", file=sys.stderr)
