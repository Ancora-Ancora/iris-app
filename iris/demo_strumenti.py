"""Demo of a Turn with tools: no key, no network, a scripted model.

    python -m iris.demo_strumenti             # a message the person denies
    python -m iris.demo_strumenti approva     # a message the person approves
    python -m iris.demo_strumenti lettura     # a search: read-only, nobody is asked
    python -m iris.demo_strumenti errore      # a reminder due "domani": the tool reports an error
    python -m iris.demo_strumenti segnaposto  # recall with nothing to find: an empty result
    python -m iris.demo_strumenti chiedi      # a message: you are really asked, on the terminal
"""

from __future__ import annotations

import argparse
import json
import sys

from iris.gates.approval import ApprovalGate, ask_on_terminal
from iris.harness.gateway import LLMProvider
from iris.harness.tool_turn import run_turn
from iris.mock_backend.store import Store
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.tools import build_registry

_MESSAGE = {"to": "Marta Rossi", "text": "I arrive at 8."}
# mode: (tool, arguments)
_CALLS: dict[str | None, tuple[str, dict]] = {
    None: ("send_message", _MESSAGE),
    "approva": ("send_message", _MESSAGE),
    "chiedi": ("send_message", _MESSAGE),
    "lettura": ("search_web", {"query": "risotto recipe"}),
    "errore": ("set_reminder", {"text": "Call Anna", "due_at": "domani"}),
    "segnaposto": ("recall", {"query": "Anna"}),
}
_MODES = tuple(mode for mode in _CALLS if mode is not None)


class _ScriptedProvider(LLMProvider):
    """Asks for one call, then answers with a text that matches what really happened."""

    def __init__(self, call: ToolCall):
        self._call = call
        self._count = 0

    def _answer(self, messages) -> str:
        content = messages[-1]["content"]
        if self._call.name == "send_message":
            if content.startswith("DENIED"):
                return "I did not send the message: it was not approved."
            if content.startswith("ERROR"):
                return "I could not send the message."
            return "I sent the message."
        if content.startswith("ERROR"):
            return "I could not set the reminder: the date was not valid."
        return "Done: here is what the tool returned."

    def complete(self, messages, tools=None):
        self._count += 1
        names = ", ".join(t["name"] for t in tools) if tools else "none"
        print(f"request {self._count}: tools offered: {names}")
        print(f"  messages: {', '.join(m['role'] for m in messages)}")
        for message in messages:
            if message["role"] == "tool":
                print(f"  tool content: {message['content']}")
        if self._count == 1:
            return LLMResponse(
                content="",
                tool_calls=[self._call],
                usage=Usage(100, 20),
                finish_reason="tool_calls",
            )
        return LLMResponse(
            content=self._answer(messages),
            tool_calls=[],
            usage=Usage(100, 20),
            finish_reason="stop",
        )


def _simulated(answer: bool):
    def ask(description: str) -> bool:
        print(description)
        print(f"simulated answer: {'y' if answer else 'n'}")
        return answer

    return ask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.demo_strumenti", description="Demo of a Turn with tools and approval."
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=_MODES,
        help="approva: the message is approved; lettura: a search; errore: a Tool error; "
        "segnaposto: recall; chiedi: you are asked on the terminal",
    )
    args = parser.parse_args(argv)
    store = Store()
    registry = build_registry(store)
    name, arguments = _CALLS[args.mode]
    call = ToolCall("call-1", name, json.dumps(arguments))
    ask = ask_on_terminal if args.mode == "chiedi" else _simulated(args.mode == "approva")
    gate = ApprovalGate(registry, ask)
    sent_before = len(store.list_messages())
    provider = _ScriptedProvider(call)
    messages = [
        {"role": "system", "content": "You are IRIS."},
        {"role": "user", "content": "Do it."},
    ]
    result = run_turn(provider, messages, registry, gate)
    print(f"outcomes: {', '.join(f'{o.call.name} {o.status}' for o in result.outcomes)}")
    print(f"answer: {result.answer}")
    print(f"messages sent: {len(store.list_messages()) - sent_before}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
