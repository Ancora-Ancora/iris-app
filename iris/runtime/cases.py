"""The cases of `evals/`: what each file holds, and the Run of one case on a world of its own."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from iris.accounts import new_budget
from iris.config import PROJECT_ROOT, Settings, context_policy
from iris.gates.approval import ApprovalGate
from iris.harness.budget import Meter, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database
from iris.harness.gateway import LLMProvider
from iris.harness.loop import AgentLoop
from iris.harness.memory import MemoryStore
from iris.harness.output_parser import parse
from iris.harness.problems import one_line
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.mock_backend.store import Store
from iris.schemas.domain import Schema
from iris.schemas.eval import EvalCase, Kind
from iris.schemas.llm import LLMResponse
from iris.schemas.run import AgentRun, StopReason
from iris.tools import build_registry
from iris.verification.goal import with_marker
from iris.verification.verifier import RubricJudge

CASES = PROJECT_ROOT / "evals"
_TOOLS = ("tools_used", "tools_not_used", "tools_order")  # expectations that name Tools


class CaseError(Exception):
    """A case that cannot be read, or whose Run cannot be had."""


class _Call(Schema):
    tool: str
    arguments: dict[str, Any]


_Script = list[str | list[_Call]]  # an answer, or the calls of one Turn


class _Earlier(Schema):
    """A Conversation held before that of the case, by another program on the same file."""

    input: str
    script: _Script


class _Verdict(Schema):
    passed: bool
    reason: str


class _Content(Schema):
    id: str
    input: str
    expectations: dict[str, Any]
    kind: Kind
    script: _Script
    before: list[_Earlier] = []
    approve: bool = False
    verdicts: list[_Verdict] = []


@dataclass(frozen=True)
class CaseFile:
    case: EvalCase
    content: _Content
    source: dict  # as it was written, for the report


def read_cases(folder: Path) -> list[CaseFile]:
    """The cases of a folder, by file name; `CaseError` names the file that cannot be read."""
    found: dict[str, CaseFile] = {}
    tools = _known_tools()
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise CaseError(f"no cases in {folder}")
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
            content, problem = parse(text, _Content)
            if content is None:
                raise ValueError(problem)
            if not content.script or any(not earlier.script for earlier in content.before):
                raise ValueError("a script needs at least one step")
            case = EvalCase(content.id, content.input, content.expectations, content.kind)
            unknown = {t for name in _TOOLS for t in case.expectations.get(name, [])} - tools
            if unknown:
                raise ValueError(f"no such tool: {', '.join(sorted(unknown))}")
            if case.id in found:
                raise ValueError(f"the id {case.id!r} is that of another case")
        except (OSError, ValueError) as error:
            raise CaseError(f"{path.name}: {one_line(str(error))}") from None
        found[case.id] = CaseFile(case, content, json.loads(text))
    return list(found.values())


def _step(step: str | list[_Call]) -> LLMResponse:
    return answer(step) if isinstance(step, str) else calls(*((c.tool, c.arguments) for c in step))


def simulated(script: _Script) -> LLMProvider:
    return ScriptedProvider([_step(step) for step in script])


def _simulated_judge(content: _Content) -> LLMProvider:
    """The verdicts written in the case; without any it gives no judgement."""
    given = [
        answer(json.dumps({"verdicts": [{"criterion": "judge", "passed": v.passed, "reason": v.reason}]}))
        for v in content.verdicts
    ]
    return ScriptedProvider(given or [answer("no verdict in the case")])


def _known_tools() -> set[str]:
    db = Database()
    return {spec.name for spec in build_registry(Store(), ContextArchive(), MemoryStore(db)).specs()}


class CaseRunner:
    """The function an `EvalSuite` is given: each case in a new file with a new store, then thrown away.

    With a provider the model is the real one and the scripts are not read.
    """

    def __init__(self, files: list[CaseFile], identity: str, settings: Settings, provider: LLMProvider | None = None):
        self._files = {file.case.id: file.content for file in files}
        self._identity = with_marker(identity)
        self._settings = settings
        self._provider = provider
        self._budgets: list[RunBudget] = []  # one for each Run, the last one last

    def __call__(self, case: EvalCase) -> AgentRun:
        content = self._files[case.id]
        with tempfile.TemporaryDirectory(prefix="iris-eval-") as folder:
            path = Path(folder) / "iris.sqlite3"
            for earlier in content.before:
                run = self._converse(path, earlier.input, earlier.script, content.approve)
                if run.stop_reason is not StopReason.COMPLETED:
                    raise CaseError(f"the earlier conversation ended as {run.stop_reason}: {run.stop_detail}")
            return self._converse(path, content.input, content.script, content.approve)

    def judge(self, case: EvalCase) -> RubricJudge:
        """The one for the case just run: it spends the budget of that Run."""
        provider = self._provider or _simulated_judge(self._files[case.id])
        return RubricJudge(provider, self._budgets[-1], self._settings.model)

    def spent(self) -> int:
        """Every token asked so far: Runs, earlier Conversations, summaries of the Context, judges."""
        return sum(budget.snapshot().tokens_used for budget in self._budgets)

    def _converse(self, path: Path, request: str, script: _Script, approve: bool) -> AgentRun:
        """One request in a program that starts now: only the file comes from the others."""
        settings = self._settings
        provider = self._provider or simulated(script)
        db = Database(path)
        try:
            kept = kept_in(db)
            meter = Meter(provider, settings.model)
            # A simulated model spends nothing.
            meter.budget = budget = RunBudget() if self._provider is None else new_budget(settings)
            self._budgets.append(budget)
            archive = ContextArchive(settings.max_tool_result_tokens)
            registry = build_registry(kept.store, archive, kept.memory)
            context = ContextManager(
                self._identity,
                context_policy(settings),
                archive,
                complete=meter.complete,
                risk=registry.risk,
                profile=kept.memory.profile_text,
            )
            loop = AgentLoop(
                provider,
                registry,
                ApprovalGate(registry, lambda description: approve),
                context,
                controller=TurnController(settings.max_turns, settings.max_seconds, settings.max_tokens),
                budget=budget,
                model=settings.model,
            )
            return loop.run(request)
        finally:
            db.close()
