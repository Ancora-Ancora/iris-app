"""Short, bounded descriptions of what is wrong with a model's output or a tool call."""

import json
from collections.abc import Iterable

from pydantic import ValidationError

from iris.schemas.text import spelled_out

MAX_PROBLEMS = 10
MAX_PROBLEM_LENGTH = 200


def one_line(text: str) -> str:
    """The text on one line, without control characters: safe to print as an error."""
    printable = "".join(c if c.isprintable() else " " for c in text)
    return " ".join(printable.split())


def quoted(name: str) -> str:
    """A name on one line, so that no two read the same: as it is when the eye can tell all of it.

    Else between quotes as JSON writes it, what the eye cannot tell by its code (`spelled_out`). So is one
    with a space at an end, which is easily lost, or a quote at the start, which would read as quoted.
    Not `one_line`: it would make one of two names that differ by their spaces.
    """
    if name == name.strip() and not name.startswith('"') and spelled_out(name) == name:
        return name
    return spelled_out(json.dumps(name, ensure_ascii=False))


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
