"""Demo of the correction loop: no key, no network, a scripted model.

    python -m iris.demo_recupero            # one bad answer, then a good one
    python -m iris.demo_recupero esempi     # which answers the parser accepts or refuses
    python -m iris.demo_recupero esaurito   # every answer bad: the loop gives up
"""

from __future__ import annotations

import argparse

from iris.harness.gateway import LLMProvider
from iris.harness.output_parser import (
    OutputValidationError,
    parse,
    parse_with_retry,
    schema_instructions,
)
from iris.schemas.domain import AgentResponse, Contact, Reminder
from iris.schemas.llm import LLMResponse, Usage

_VALID = (
    '{"message": "I can remind you tomorrow at 9.", '
    '"actions": ["Create a reminder for tomorrow at 9"], "needs_approval": false}'
)
_VALID_CONTACT = '{"id": "c1", "name": "Anna", "channel": "email", "address": "anna@example.com"}'


class _ScriptedProvider(LLMProvider):
    """Answers with fixed texts in order (the last one repeats) and prints each request."""

    def __init__(self, answers: list[str]):
        self._answers = answers
        self._count = 0

    def complete(self, messages, tools=None):
        self._count += 1
        if len(messages) > 2:
            print(f"  correction sent: {messages[-1]['content']}")
        roles = ", ".join(m["role"] for m in messages)
        print(f"request {self._count}: {len(messages)} messages ({roles})")
        text = self._answers[min(self._count, len(self._answers)) - 1]
        print(f"  model answered: {text}")
        return LLMResponse(content=text, tool_calls=[], usage=Usage(100, 20), finish_reason="stop")


EXAMPLES: tuple[tuple[str, str, type], ...] = (
    ("prose", "Sure, I will remind you tomorrow.", AgentResponse),
    ("truncated JSON", '{"message": "I can do that", "actions": ["Create a rem', AgentResponse),
    ("sentence before the JSON", "Here is the answer: " + _VALID, AgentResponse),
    ("missing field", '{"message": "I can do that", "actions": []}', AgentResponse),
    (
        "unknown field",
        '{"message": "I can do that", "actions": [], "needs_approval": false, "mood": "happy"}',
        AgentResponse,
    ),
    (
        "wrong type",
        '{"message": "I can do that", "actions": "none", "needs_approval": false}',
        AgentResponse,
    ),
    (
        "not a date",
        '{"id": "r1", "text": "Call Anna", "due_at": "tomorrow", "done": false}',
        Reminder,
    ),
    (
        "date without offset",
        '{"id": "r1", "text": "Call Anna", "due_at": "2026-01-20T10:00:00", "done": false}',
        Reminder,
    ),
    (
        "unknown channel",
        '{"id": "c1", "name": "Anna", "channel": "fax", "address": "anna@example.com"}',
        Contact,
    ),
    (
        "blank text",
        '{"id": "r1", "text": "   ", "due_at": "2026-01-20T10:00:00+01:00", "done": false}',
        Reminder,
    ),
    ("valid JSON", _VALID, AgentResponse),
    ("JSON in a code block", "```json\n" + _VALID_CONTACT + "\n```", Contact),
)


def _messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": schema_instructions(AgentResponse)},
        {"role": "user", "content": "Remind me tomorrow at 9."},
    ]


def _demo_default() -> None:
    provider = _ScriptedProvider(["Sure, I will remind you tomorrow at 9.", _VALID])
    result = parse_with_retry(provider, _messages(), AgentResponse)
    print(result.model_dump_json())


def _demo_examples() -> None:
    for label, raw, schema in EXAMPLES:
        _, error = parse(raw, schema)
        print(f"{label}: accepted" if error is None else f"{label}: refused: {error}")
        for line in raw.splitlines():
            print(f"  {line}")


def _demo_exhausted() -> None:
    provider = _ScriptedProvider(["Sure, I will remind you tomorrow at 9."])
    try:
        parse_with_retry(provider, _messages(), AgentResponse, max_attempts=3)
    except OutputValidationError as error:
        print(f"OutputValidationError: {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.demo_recupero", description="Demo of the output correction loop."
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("esempi", "esaurito"),
        help="esempi: the gallery of answers; esaurito: every attempt fails",
    )
    args = parser.parse_args(argv)
    {None: _demo_default, "esempi": _demo_examples, "esaurito": _demo_exhausted}[args.mode]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
