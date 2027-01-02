"""Short, bounded descriptions of what is wrong with a model's output or a tool call."""

import json
from collections.abc import Iterable

from pydantic import ValidationError

MAX_PROBLEMS = 10
MAX_PROBLEM_LENGTH = 200


def one_line(text: str) -> str:
    """The text on one line, without control characters: safe to print as an error."""
    printable = "".join(c if c.isprintable() else " " for c in text)
    return " ".join(printable.split())


def quoted(name: str, *, always: bool = False) -> str:
    """A name on one line and as it is: one holding what no line shows is quoted, that escaped.

    Not `one_line`: it would make one of two names that differ by their spaces.
    """
    if name.isprintable() and not always:
        return name
    written = json.dumps(name, ensure_ascii=False)
    # JSON leaves the line separators of Unicode as they are.
    return "".join(c if c.isprintable() else json.dumps(c)[1:-1] for c in written)


def describe(problems: Iterable[str]) -> str:
    """At most 10 problems of at most 200 characters each, on one line."""
    shown: list[str] = []
    total = 0
    for problem in problems:
        total += 1
        if total <= MAX_PROBLEMS:
            line = one_line(problem)
            if len(line) > MAX_PROBLEM_LENGTH:
                line = line[: MAX_PROBLEM_LENGTH - 1] + "…"
            shown.append(line)
    if total > MAX_PROBLEMS:
        extra = total - MAX_PROBLEMS
        shown.append(f"and {extra} more problem{'' if extra == 1 else 's'}")
    return "; ".join(shown)


def duplicate_keys(text: str) -> list[str]:
    """Distinct names repeated within one JSON object, at any depth; never raises.

    Inner objects finish decoding first, so their names come first. Text that is not JSON
    gives an empty list: reporting it is the job of the schema validation.
    """
    found: list[str] = []
    reported: set[str] = set()

    def collect(pairs: list[tuple[str, object]]) -> dict[str, object]:
        seen: set[str] = set()
        for key, _ in pairs:
            if key in seen and key not in reported:
                reported.add(key)
                found.append(key)
            seen.add(key)
        return dict(pairs)

    try:
        json.loads(text, object_pairs_hook=collect)
    except Exception:
        return []
    return found


def validation_problems(exc: ValidationError) -> list[str]:
    """One `<field path>: <message>` per error, never the received value."""
    problems = []
    for item in exc.errors(include_input=False, include_url=False):
        where = ".".join(str(part) for part in item["loc"])
        problems.append(f"{where}: {item['msg']}" if where else item["msg"])
    return problems
