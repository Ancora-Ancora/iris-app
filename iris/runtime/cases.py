"""The cases of `evals/`: what each file holds, and the Run of one case on a world of its own."""

from __future__ import annotations

import itertools
import json
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from iris.accounts import new_budget
from iris.config import PROJECT_ROOT, ConfigError, Settings, context_policy
from iris.gates.approval import ApprovalGate
from iris.harness.budget import Meter, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database
from iris.harness.gateway import LLMProvider
from iris.harness.loop import AgentLoop
from iris.harness.memory import MemoryStore
from iris.harness.now import local_now
from iris.harness.output_parser import parse
from iris.harness.problems import one_line
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.mock_backend.store import Store
from iris.modes import Mode, open_mode
from iris.rag.embeddings import embedding_name, embeddings_from_config
from iris.rag.index import DocumentIndex
from iris.rag.ingest import ingest
from iris.rag.retriever import Retriever
from iris.rag.scripted import WordEmbeddings
from iris.runtime.reports import COMPLETE, MINIMAL
from iris.schemas.domain import Schema
from iris.schemas.eval import EvalCase, Kind
from iris.schemas.llm import LLMResponse
from iris.schemas.run import AgentRun, StopReason
from iris.tools import build_registry, load_skill, search_docs
from iris.verification.goal import with_marker
from iris.verification.verifier import RubricJudge
from iris.workspace.workspace import Workspace

CASES = PROJECT_ROOT / "evals"
_SIMULATED_SCORE = 0.1  # the threshold for vectors made by words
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
    documents: dict[str, str] = {}  # name -> text, with its header: what `search_docs` finds
    before: list[_Earlier] = []
    approve: bool = False
    verdicts: list[_Verdict] = []
    mode: str | None = None  # for a case that depends on one; else that of the suite


@dataclass(frozen=True)
class CaseFile:
    case: EvalCase
    content: _Content
    source: dict  # as it was written, for the report
    name: str  # of the file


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
            named = {t for name in _TOOLS for t in case.expectations.get(name, [])}
            if "first_tool" in case.expectations:
                named.add(case.expectations["first_tool"])
            unknown = named - tools
            if unknown:
                raise ValueError(f"no such tool: {', '.join(sorted(unknown))}")
            if any(Path(name).name != name for name in content.documents):
                raise ValueError("a document needs a plain file name")
            if case.id in found:
                raise ValueError(f"the id {case.id!r} is that of another case")
        except (OSError, ValueError) as error:
            raise CaseError(f"{path.name}: {one_line(str(error))}") from None
        found[case.id] = CaseFile(case, content, json.loads(text), path.name)
    return list(found.values())


def _named_modes(files: list[CaseFile], settings: Settings) -> dict[str, Mode]:
    """Every Mode the cases name, each opened once."""
    found: dict[str, Mode] = {}
    for file in files:
        name = file.content.mode
        if name is None or name in found:
            continue
        try:
            found[name] = open_mode(settings, name)
        except ConfigError as error:
            raise CaseError(f"{file.name}: mode: {error}") from None
    return found


def _step(step: str | list[_Call]) -> LLMResponse:
    return answer(step) if isinstance(step, str) else calls(*((c.tool, c.arguments) for c in step))


def simulated(script: _Script) -> LLMProvider:
    # Ids numbered within the script: those of `calls` count on for the whole process, and a longer
    # one would make the size of a Context depend on what ran before.
    ids = itertools.count(1)
    steps = [_step(step) for step in script]
    return ScriptedProvider(
        [replace(s, tool_calls=[replace(c, id=f"call_{next(ids)}") for c in s.tool_calls]) for s in steps]
    )


def _simulated_judge(content: _Content) -> LLMProvider:
    """The verdicts written in the case; without any it gives no judgement."""
    given = [
        answer(json.dumps({"verdicts": [{"criterion": "judge", "passed": v.passed, "reason": v.reason}]}))
        for v in content.verdicts
    ]
    return ScriptedProvider(given or [answer("no verdict in the case")])


def _known_tools() -> set[str]:
    db = Database()
    nowhere = Workspace(Path(), "nobody", writable=False)  # for the specs of its Tools alone
    known = build_registry(Store(), ContextArchive(), MemoryStore(db), workspace=nowhere).specs()
    return {spec.name for spec in (*known, search_docs.SPEC, load_skill.SPEC)}


@dataclass
class _Taken:
    """What the Runs of one case took, earlier Conversations included."""

    contexts: list[int] = field(default_factory=list)  # tokens of each Context built, in order
    seconds: float = 0.0


class CaseRunner:
    """The function an `EvalSuite` is given: each case in a new file, store and Workspace, then thrown away.

    A case is pursued in `mode`, or in the one it names; a named one that cannot be opened is a
    `CaseError` before any case runs. With a provider the model is the real one and the scripts are
    not read. `clock` tells the Runs the date and time.
    """

    def __init__(
        self,
        files: list[CaseFile],
        mode: Mode,
        settings: Settings,
        provider: LLMProvider | None = None,
        *,
        clock: Callable[[], datetime] = local_now,
        minimal: bool = False,
    ):
        self._files = {file.case.id: file.content for file in files}
        self._mode = mode
        self._named = _named_modes(files, settings)
        self._settings = settings
        self._provider = provider
        self._budgets: list[RunBudget] = []  # one for each Run, the last one last
        self._clock = clock
        self._minimal = minimal
        self._taken: dict[str, _Taken] = {}  # by case, of the last time it ran

    def __call__(self, case: EvalCase) -> AgentRun:
        content = self._files[case.id]
        taken = self._taken[case.id] = _Taken()
        with tempfile.TemporaryDirectory(prefix="iris-eval-") as folder:
            path = Path(folder) / "iris.sqlite3"
            # Never that of the Owner; the earlier Conversations of the case leave their files in it.
            workspace = Workspace.for_user(self._settings.user, root=Path(folder) / "files")
            with self._indexed(content.documents, Path(folder)) as retriever:
                return self._after_earlier(path, content, retriever, workspace, taken)

    def _after_earlier(
        self, path: Path, content: _Content, retriever: Retriever | None, workspace: Workspace, taken: _Taken
    ) -> AgentRun:
        mode = self._mode if content.mode is None else self._named[content.mode]
        for earlier in content.before:
            run = self._converse(
                path, mode, earlier.input, earlier.script, content.approve, retriever, workspace, taken
            )
            if run.stop_reason is not StopReason.COMPLETED:
                raise CaseError(f"the earlier conversation ended as {run.stop_reason}: {run.stop_detail}")
        return self._converse(
            path, mode, content.input, content.script, content.approve, retriever, workspace, taken
        )

    @contextmanager
    def _indexed(self, documents: dict[str, str], folder: Path) -> Iterator[Retriever | None]:
        """The documents of a case in an index of its own; None without any."""
        if not documents:
            yield None
            return
        for name, text in documents.items():
            (folder / name).write_text(text, encoding="utf-8")
        live = self._provider is not None
        embeddings = embeddings_from_config(self._settings) if live else WordEmbeddings()
        index = DocumentIndex(folder / "knowledge", embedding_name(embeddings))
        try:
            paths = [str(folder / name) for name in documents]
            if errors := ingest(paths, index=index, embeddings=embeddings, root=folder).errors:
                raise CaseError(f"a document cannot be indexed: {next(iter(errors.values()))}")
            yield Retriever(index, embeddings, self._settings.retrieval_min_score if live else _SIMULATED_SCORE)
        finally:
            index.close()

    @property
    def mode(self) -> str:
        """The name of the Mode of the cases that name none."""
        return self._mode.name

    @property
    def harness(self) -> str:
        """The harness its Runs are made on."""
        return MINIMAL if self._minimal else COMPLETE

    def contexts(self, case: EvalCase) -> list[int]:
        """The tokens of every Context built the last time the case ran, earlier Conversations included."""
        return list(self._taken.get(case.id, _Taken()).contexts)

    def seconds(self, case: EvalCase) -> float:
        """How long those same Runs lasted, together."""
        return self._taken.get(case.id, _Taken()).seconds

    def judge(self, case: EvalCase) -> RubricJudge:
        """The one for the case just run: it spends the budget of that Run."""
        provider = self._provider or _simulated_judge(self._files[case.id])
        return RubricJudge(provider, self._budgets[-1], self._settings.model)

    def spent(self) -> int:
        """Every token asked so far: Runs, earlier Conversations, summaries of the Context, judges."""
        return sum(budget.snapshot().tokens_used for budget in self._budgets)

    def _converse(
        self,
        path: Path,
        mode: Mode,
        request: str,
        script: _Script,
        approve: bool,
        retriever: Retriever | None,
        workspace: Workspace,
        taken: _Taken,
    ) -> AgentRun:
        """One request in a program that starts now: only the file comes from the others.

        The Contexts it builds and the time of its Run are added to `taken`, also when the Run raises.
        """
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
            registry = mode.equip(
                build_registry(kept.store, archive, kept.memory, retriever, workspace=workspace)
            )
            context = ContextManager(
                with_marker(mode.prompt),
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
                controller=TurnController(
                    settings.max_turns, settings.max_seconds, settings.max_tokens, clock=self._clock
                ),
                budget=budget,
                model=settings.model,
                minimal=self._minimal,
            )
            started = time.perf_counter()
            try:
                return loop.run(request)
            finally:
                taken.seconds += time.perf_counter() - started
                taken.contexts.extend(measure.tokens for measure in context.measures.requests)
        finally:
            db.close()
