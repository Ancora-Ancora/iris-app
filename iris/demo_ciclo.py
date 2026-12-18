"""Demo of a Run of the agent loop: no key, no network, a scripted model.

    python -m iris.demo_ciclo            # a task of two steps: a search, then a note
    python -m iris.demo_ciclo limite     # a model that never stops asking (3 Turns)
    python -m iris.demo_ciclo diniego    # a message the person denies
    python -m iris.demo_ciclo errore     # the provider fails
    python -m iris.demo_ciclo tempo      # a simulated clock past the time limit
    python -m iris.demo_ciclo costo      # a simulated usage past the token limit
    python -m iris.demo_ciclo chiedi     # a message: you are really asked, on the terminal
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta

from iris.gates.approval import ApprovalGate, ask_on_terminal
from iris.harness.gateway import ProviderError
from iris.harness.loop import AgentLoop
from iris.harness.problems import one_line
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.tool_turn import DENIED
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import Turn
from iris.tools import build_registry

_MESSAGE = ("send_message", {"to": "Marta Rossi", "text": "I arrive at 8."})
_SEARCH = ("search_web", {"query": "risotto recipe"})
_NOTE = ("save_note", {"content": "Risotto: toast the rice, add stock a ladle at a time."})
_MODES = ("limite", "diniego", "errore", "tempo", "costo", "chiedi")


class _PrintingProvider(ScriptedProvider):
    """A scripted provider that prints each request it receives."""

    def complete(self, messages, tools=None) -> LLMResponse:
        names = ", ".join(t["name"] for t in tools) if tools else "none"
        print(f"request {len(self.requests) + 1}: tools offered: {names}")
        print(f"  messages: {', '.join(m['role'] for m in messages)}")
        return super().complete(messages, tools)


def _turn_line(turn: Turn) -> str:
    if not turn.proposed_calls:
        return f"turn {turn.index}: answer"
    results = {r.call_id: r for r in turn.results}
    parts = []
    for call in turn.proposed_calls:
        result = results.get(call.id)
        if result is None or result.error is not None:
            status = "denied" if result is not None and result.error == DENIED else "failed"
        else:
            status = "done"
        parts.append(f"{one_line(call.name)} {status}")
    return f"turn {turn.index}: " + ", ".join(parts)


def _simulated(description: str) -> bool:
    print(f"question: {description.splitlines()[0]} -> n")
    return False


def _script(mode: str | None):
    """The scripted steps, the controller limits and the clock of a scenario."""
    if mode == "limite":
        return [calls(_SEARCH)], {"max_turns": 3}, None
    if mode in ("diniego", "chiedi"):
        text = "I handled the message as you decided."
        return [calls(_MESSAGE), answer(text)], {}, None
    if mode == "errore":
        return (
            [calls(_NOTE), ProviderError("simulated failure: the model is unreachable")],
            {},
            None,
        )
    if mode == "tempo":
        clock = FakeClock(datetime(2026, 1, 1, 9, 0), step=timedelta(seconds=45))
        return [calls(_SEARCH)], {"max_seconds": 60}, clock
    if mode == "costo":
        return [calls(_SEARCH, usage=Usage(500, 100))], {"max_tokens": 1000}, None
    steps = [calls(_SEARCH), calls(_NOTE), answer("I found a risotto recipe and saved a note.")]
    return steps, {}, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.demo_ciclo", description="Demo of a Run of the agent loop."
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=_MODES,
        help="limite: turn limit; diniego: a denied message; errore: a provider failure; "
        "tempo: time limit; costo: token limit; chiedi: you are asked on the terminal",
    )
    args = parser.parse_args(argv)
    steps, limits, clock = _script(args.mode)
    store = Store()
    registry = build_registry(store)
    gate = ApprovalGate(registry, ask_on_terminal if args.mode == "chiedi" else _simulated)
    controller = TurnController(**limits, **({"clock": clock} if clock else {}))
    loop = AgentLoop(
        _PrintingProvider(steps),
        registry,
        gate,
        "You are IRIS.",
        controller=controller,
        on_turn=lambda turn: print(_turn_line(turn)),
    )
    run = loop.run("Do it.")
    stop = f"stop: {run.stop_reason.value}"
    if run.stop_detail:
        stop += f" ({one_line(run.stop_detail)})"
    print(stop)
    print(f"answer: {run.final_message}")
    print(f"messages sent: {len(store.list_messages())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
