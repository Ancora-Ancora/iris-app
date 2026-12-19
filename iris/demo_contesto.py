"""Demo of the Context at work: no key, no network, a scripted model.

    python -m iris.demo_contesto             # the 30-exchange Conversation, compaction off and on
    python -m iris.demo_contesto archivio    # a huge result archived, read back in part
    python -m iris.demo_contesto ripartenza  # a Restart from a clean context, with its Handoff
    python -m iris.demo_contesto budget      # a request stopped by the context budget
"""

from __future__ import annotations

import argparse
import re
import sys

from iris.gates.approval import ApprovalGate
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.problems import one_line
from iris.harness.loop import AgentLoop
from iris.harness.sample import EXCHANGES, FACTS, SAMPLE_POLICIES, SampleResult, run_sample
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.mock_backend.store import Store
from iris.harness.tokens import estimate, message_tokens
from iris.schemas.context import ContextPolicy, Message
from iris.schemas.llm import LLMResponse, Usage
from iris.run_output import context_log, measures_line, stop_line
from iris.schemas.run import Turn
from iris.schemas.tools import RiskLevel, ToolSpec
from iris.tools import build_registry

DETAIL = "ZX-FAKE-0000"  # invented, not a real code
_LINES = 400
_DETAIL_LINE = 237
_MODES = ("archivio", "ripartenza", "budget")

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


HEADER = (
    "configuration", "budget", "share", "recent", "requests", "total", "peak", "reused",
    "compactions", "restarts", "summaries", "facts kept",
)
_RESTART_BUDGET = 2000
_RESTART_READS = 3
_LOG_LINES = 30


def _row(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(cells) + " |"


def _holds(request: list[dict], text: str) -> bool:
    return any(text in str(message.get("content", "")) for message in request)


def comparison_lines(results: tuple[tuple[str, SampleResult], ...] | None = None) -> list[str]:
    """The table of the configurations, then the first fact lost by the one that loses facts.

    All of it is computed from the runs: the fact, the last exchange whose request holds it and the
    archive reference where it still is.
    """
    if results is None:
        results = tuple((name, run_sample(policy)) for name, policy in SAMPLE_POLICIES)
    policies = dict(SAMPLE_POLICIES)
    lines = [_row(HEADER), _row(("---",) * len(HEADER))]
    for name, result in results:
        measures, policy = result.measures, policies[name]
        summaries = measures.summaries
        lines.append(_row((
            name, str(policy.max_tokens), f"{policy.compact_threshold:g}", str(policy.keep_recent),
            str(len(measures.requests)), str(measures.total), str(measures.peak),
            str(sum(m.reused for m in measures.requests)), str(measures.compactions),
            str(measures.restarts), f"{summaries.input_tokens}+{summaries.output_tokens}",
            f"{result.kept} of {len(FACTS)}",
        )))
    for name, result in results:
        lost = [fact for fact in FACTS if fact not in result.answer]
        if not lost:
            continue
        fact, last = lost[0], result.requests
        held = [n for n, request in enumerate(last, 1) if _holds(request, fact)]
        refs = sorted(set(re.findall(r"arc-\d+", "\n".join(m["content"] for m in last[-1]))))
        kept_in = [ref for ref in refs if fact in result.archive.read(ref)]
        where = ", ".join(kept_in) if kept_in else "nowhere"
        lines += [
            "",
            f'Configuration "{name}": first fact lost "{fact}"; no request holds it after '
            f"exchange {held[-1]} of {len(EXCHANGES)}; still in the archive at {where}.",
        ]
        break
    return lines


def _log_part(part: int) -> str:
    return "\n".join(f"part {part}, entry {n}: routine check, nothing unusual." for n in range(_LOG_LINES))


class _RestartProvider(ScriptedProvider):
    """Saves a note, reads parts of a log until the context restarts, then answers."""

    def __init__(self) -> None:
        steps = [calls(("save_note", {"content": "Checking the log"}))]
        steps += [calls(("read_log", {"part": n})) for n in range(1, _RESTART_READS + 1)]
        steps.append(answer("The log shows nothing unusual."))
        super().__init__(steps)
        self.handoff: str | None = None

    def complete(self, messages, tools=None) -> LLMResponse:
        if self.handoff is None:
            for message in messages:
                if str(message["content"]).startswith("[restart:"):
                    self.handoff = message["content"]
        return super().complete(messages, tools)


_LOG_SPEC = ToolSpec(
    name="read_log",
    description="Returns one part of the activity log.",
    parameters={
        "type": "object",
        "properties": {"part": {"type": "integer"}},
        "required": ["part"],
        "additionalProperties": False,
    },
    risk=RiskLevel.READ_ONLY,
)


def _restart_demo() -> int:
    archive = ContextArchive()
    registry = build_registry(Store(), archive)
    registry.register(_LOG_SPEC, lambda part: _log_part(part))
    policy = ContextPolicy(max_tokens=_RESTART_BUDGET, compact_threshold=1)
    provider = _RestartProvider()

    def complete(messages: list[dict]) -> LLMResponse:
        text = "Read the remaining parts of the log, then report."
        used = sum(message_tokens(Message(m["role"], str(m["content"]))) for m in messages)
        return answer(text, Usage(used, estimate(text)))

    context = ContextManager("You are IRIS.", policy, archive, complete=complete, risk=registry.risk)
    loop = AgentLoop(provider, registry, ApprovalGate(registry, lambda _: False), context)
    with context_log(False):
        run = loop.run("Check the activity log and tell me if anything is unusual.")
        context.keep(run)
    measures = context.measures
    print(provider.handoff or "no restart happened")
    print(f"restarts: {measures.restarts}")
    print(f"peak: {measures.peak} of {policy.max_tokens}")
    print(measures_line(measures))
    print(stop_line(run))
    print(f"answer: {run.final_message}")
    return 0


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
        nargs="?",
        choices=_MODES,
        help="none: the sample Conversation with compaction off and on; "
        "archivio: a huge result archived and read back in part; "
        "ripartenza: a Restart and its Handoff; budget: a request stopped by the budget",
    )
    args = parser.parse_args(argv)
    if args.mode is None:
        print("\n".join(comparison_lines()))
        return 0
    if args.mode == "ripartenza":
        return _restart_demo()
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
    print(stop_line(run))
    print(f"answer: {run.final_message}")
    if args.mode == "budget":
        print(f"requests sent: {len(provider.requests)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
