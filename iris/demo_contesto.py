"""Demo of the Context at work: no key, no network, a scripted model.

    python -m iris.demo_contesto archivio  # a huge result archived, read back in part
    python -m iris.demo_contesto budget    # a request stopped by the context budget
"""

from __future__ import annotations

import argparse
import re
import sys

from iris.gates.approval import ApprovalGate
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.problems import one_line
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.mock_backend.store import Store
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse
from iris.schemas.run import Turn
from iris.schemas.tools import RiskLevel, ToolSpec
from iris.tools import build_registry

DETAIL = "ZX-FAKE-0000"  # invented, not a real code
_LINES = 400
_DETAIL_LINE = 237
_MODES = ("archivio", "budget")

_REPORT_SPEC = ToolSpec(
    name="read_report",
    description="Returns the whole quarterly report.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskLevel.READ_ONLY,
)


def _report() -> str:
    lines = [f"line {n}: nothing to report for this entry." for n in range(_LINES)]
    lines[_DETAIL_LINE] = f"line {_DETAIL_LINE}: the access code is {DETAIL}."
    return "\n".join(lines)


class _ArchiveProvider(ScriptedProvider):
    """Prints each request; the final answer is built from what read_archive returned."""

    def __init__(self, context: ContextManager) -> None:
        steps = [
            calls(("read_report", {})),
            calls(("read_archive", {"ref": "arc-1", "offset": _DETAIL_LINE - 2, "limit": 5})),
            answer(""),
        ]
        super().__init__(steps)
        self._context = context

    def complete(self, messages, tools=None) -> LLMResponse:
        n = len(self.requests) + 1
        print(f"request {n}: about {self._context.measures.requests[-1].tokens} tokens")
        last = messages[-1]
        if n == 2:
            print(last["content"])  # the whole Excerpt
        if n == 3:
            found = re.search(r"access code is (\S+?)\.?$", last["content"], re.MULTILINE)
            code = found.group(1) if found else "unknown"
            self._steps[-1] = answer(f"The access code is {code}.")
        return super().complete(messages, tools)


def _show(turn: Turn) -> None:
    for call in turn.proposed_calls:
        print(f"call: {call.name}({call.arguments})")
    for result in turn.results:
        text = result.error or result.content
        if turn.proposed_calls and turn.proposed_calls[0].name == "read_archive":
            print(f"result: {one_line(text)}")
        else:
            print(f"result: {len(text.splitlines())} lines")
    if not turn.proposed_calls:
        print("turn: answer")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.demo_contesto", description="Demo of the Context with a scripted model."
    )
    parser.add_argument(
        "mode",
        choices=_MODES,
        help="archivio: a huge result archived and read back in part; "
        "budget: a request stopped by the budget",
    )
    args = parser.parse_args(argv)
    archive = ContextArchive()
    registry = build_registry(Store(), archive)
    if args.mode == "archivio":
        registry.register(_REPORT_SPEC, lambda: _report())
        context = ContextManager("You are IRIS.", ContextPolicy(), archive)
        provider = _ArchiveProvider(context)
    else:
        context = ContextManager("You are IRIS. " + "Be careful. " * 400, ContextPolicy(max_tokens=500))
        provider = ScriptedProvider([answer("never reached")])
    loop = AgentLoop(
        provider, registry, ApprovalGate(registry, lambda _: False), context, on_turn=_show
    )
    run = loop.run("What is the access code in the quarterly report?")
    stop = f"stop: {run.stop_reason.value}"
    if run.stop_detail:
        stop += f" ({one_line(run.stop_detail)})"
    print(stop)
    print(f"answer: {run.final_message}")
    if args.mode == "budget":
        print(f"requests sent: {len(provider.requests)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
