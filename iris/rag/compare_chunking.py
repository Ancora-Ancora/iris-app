"""Ways of cutting the documents, compared by the answers and the Citations they give on cells of tables.

    python -m iris.rag.compare_chunking FOLDER --questions FILE --transcriptions FILE   # simulated, no key
    python -m iris.rag.compare_chunking FOLDER --questions FILE --live                  # it costs money
    ... --policy recursive:300:50 --policy table:300:0                                  # others than the usual four

Each chunking has an index of its own and each question a Run of its own, all thrown away. IRIS
answers only from the passages it finds: the Tools that read whole documents or the web are not offered.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from iris.accounts import new_budget
from iris.config import ConfigError, Settings, context_policy, load_settings
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.budget import Meter, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database
from iris.harness.folders import write_new, write_whole
from iris.harness.gateway import LLMProvider, ProviderError, create_provider
from iris.harness.loop import AgentLoop
from iris.harness.multimodal import Readings, UnreadableDocument, choose, media_ref, reading_keys
from iris.harness.now import local_now
from iris.harness.problems import describe, one_line, validation_problems
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.tokens import estimate, tools_tokens
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.rag.citations import TOOL, check, contains, found_segments
from iris.rag.embeddings import EmbeddingError, Embeddings, embedding_name, embeddings_from_config
from iris.rag.index import DocumentIndex, IndexUnusable
from iris.rag.ingest import MEDIA_SUFFIXES, found_in, ingest
from iris.rag.retriever import Retriever
from iris.rag.scripted import WordEmbeddings
from iris.rag.support import CellRef, citation_supports
from iris.runtime import reports
from iris.schemas.knowledge import Chunk, ChunkPolicy, Citation
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import AgentRun, StopReason, run_as_dict
from iris.schemas.text import writable
from iris.tools import build_registry, search_web
from iris.tools.registry import ToolRegistry
from iris.verification.goal import with_marker, without_marker

POLICIES = (
    ChunkPolicy(800, 100, "fixed"),
    ChunkPolicy(800, 100, "recursive"),
    ChunkPolicy(800, 100, "table"),
    ChunkPolicy(1200, 100, "table"),
)
LABELS = {  # of the `Numbers`, as they are printed
    "right": "answers with the expected value",
    "supporting": "citations that support it",
    "not_supporting": "citations of the right document that do not",
    "segments": "segments indexed",
    "right_and_supported": "answers right and supported",
    "unverified": "citations not verified or of another document",
    "whole": "cells whole in a segment",
    "found": "cells whole in a segment found",
    "tokens": "tokens of the runs",
}
_SIMULATED_SCORE = 0.1  # the threshold for vectors made by words
_SIMULATED_RESULT = 20_000  # tokens: the simulated model does not read what is put aside
_PAGE = re.compile(r"^\[pagina (\d+)\][ \t]*$", re.M)
_QUOTED = re.compile(r'«(?:[^«»]|«[^«»]*»)*»|“[^“”]*”|"[^"\n]*"|`[^`\n]*`')
_BEFORE_UNIT = re.compile(r"(?<=\d)([*_]*)\s*([*_]*)(?=[^\W\d_]|[%‰°€$£¥])")
_AFTER_SIGN = re.compile(r"(?<=[€$£¥])([*_]*)\s*([*_]*)(?=\d)")


class CompareError(Exception):
    """The chunkings cannot be compared; the message may be shown."""


# Questions, and what counts as an answer

_Text = Annotated[str, Field(min_length=1)]


class _Cell(BaseModel):
    model_config = ConfigDict(strict=True)

    source_ref: _Text
    row: _Text
    column: _Text
    value: _Text


class _Line(BaseModel):
    model_config = ConfigDict(strict=True)

    id: _Text
    question: _Text
    cell: _Cell
    accept: Annotated[list[Annotated[list[_Text], Field(min_length=1)]], Field(min_length=1)]


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    cell: CellRef
    accept: tuple[tuple[str, ...], ...]  # alternatives, each of texts that must all be in the answer


def read_questions(path: Path) -> list[Question]:
    """One JSON object a line; `CompareError` names the line that is not a question."""
    found: dict[str, Question] = {}
    for number, line in enumerate(_text_of(path).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            read = _Line.model_validate_json(line)
        except ValidationError as error:
            raise CompareError(f"{path.name}, line {number}: {describe(validation_problems(error))}") from None
        if read.id in found:
            raise CompareError(f"{path.name}, line {number}: the id {read.id} is that of another question")
        accept = tuple(map(tuple, read.accept))
        found[read.id] = Question(read.id, read.question, CellRef(**read.cell.model_dump()), accept)
    if not found:
        raise CompareError(f"no questions in {path.name}")
    return list(found.values())


def _text_of(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise CompareError(f"{path.name} is not valid UTF-8") from None
    except OSError as error:
        raise CompareError(f"{path.name} cannot be read: {error.strerror or type(error).__name__}") from None


def right(answer: str, accept: Sequence[Sequence[str]]) -> bool:
    """Whether the answer gives the value itself: a row that it quotes also holds other values."""
    said = _spaced(_QUOTED.sub(lambda quoted: " " if "|" in quoted[0] else quoted[0], without_marker(answer)))
    return any(all(contains(_spaced(text), said) for text in way) for way in accept)


def _spaced(text: str) -> str:
    """With a space between each number and its unit or currency sign, written or not."""
    return _AFTER_SIGN.sub(r"\1 \2", _BEFORE_UNIT.sub(r"\1 \2", text))


@dataclass(frozen=True)
class Answered:
    """What came of one question with one chunking."""

    question: Question
    run: AgentRun | None = None
    failed: str | None = None  # why there is no answer to judge
    right: bool = False
    supporting: int = 0
    not_supporting: int = 0
    unverified: int = 0
    found: bool = False  # the cell, whole in a Segment that the question itself finds
    tokens: int = 0

    @property
    def right_and_supported(self) -> bool:
        return self.right and self.supporting > 0


def judged(question: Question, run: AgentRun) -> Answered:
    """The answer of a Run and its Citations; one that did not complete has neither."""
    if run.stop_reason is not StopReason.COMPLETED:
        return Answered(question, run, one_line(f"{run.stop_reason}: {run.stop_detail or 'no more is known'}"))
    said = without_marker(run.final_message or "")
    supporting = not_supporting = unverified = 0
    for one in check(said, found_segments([run])):
        if one.citation is None or one.citation.source_ref != question.cell.source_ref:
            unverified += 1
        elif citation_supports(replace(one.citation, quoted=one.extract), question.cell):
            supporting += 1
        else:
            not_supporting += 1
    return Answered(question, run, None, right(said, question.accept), supporting, not_supporting, unverified)


@dataclass(frozen=True)
class Numbers:
    """Of one chunking: the first four are those of R11, the others tell where a value was lost."""

    right: int
    supporting: int
    not_supporting: int
    segments: int
    right_and_supported: int
    unverified: int
    whole: int
    found: int
    tokens: int


# One index a chunking, one Run a question


@dataclass(frozen=True)
class _Means:
    """What the Runs are made with: the configuration of IRIS, or what stands for it without a key."""

    settings: Settings
    identity: str
    embeddings: Embeddings
    readings: Readings
    provider: LLMProvider | None  # None: a simulated model for each question


class _Index(DocumentIndex):
    """One that also remembers its Segments: a search never gives them all for certain."""

    def __init__(self, folder: Path, model: str) -> None:
        super().__init__(folder, model)
        self.segments: list[Chunk] = []

    def replace(self, source_ref: str, chunks: list[Chunk], vectors: list[list[float]], digest: str = "") -> None:
        super().replace(source_ref, chunks, vectors, digest)
        self.segments += chunks


class _Search(Retriever):
    """That of one question. A search the service failed is not one that found nothing."""

    failed: str | None = None

    def search(self, *args, **options) -> list[Chunk]:
        try:
            return super().search(*args, **options)
        except EmbeddingError as error:
            self.failed = str(error)
            raise


class _Registry(ToolRegistry):
    """The Tools of a registry but the search of the web, which goes round the documents."""

    def __init__(self, whole: ToolRegistry) -> None:
        super().__init__()
        self._tools = {name: tool for name, tool in whole._tools.items() if name != search_web.SPEC.name}


class _Quoting(LLMProvider):
    """The simulated model: it searches with the question, then quotes the row of the value, if it was found."""

    def __init__(self, question: Question) -> None:
        self._question = question

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        given = [message["content"] for message in messages if message["role"] == "tool"]
        asked = sum(estimate(message["content"]) for message in messages) + tools_tokens(tools or [])
        if not given:
            return calls((TOOL, {"query": self._question.question}), usage=Usage(asked, estimate(self._question.question)))
        said = self._said(given[-1])
        return answer(said, Usage(asked, estimate(said)))

    def _said(self, result: str) -> str:
        cell = self._question.cell
        try:
            segments = json.loads(result)["segments"]
        except (ValueError, KeyError, TypeError):  # an error of the Tool
            segments = []
        for segment in segments:
            for line in segment["text"].split("\n"):
                if contains(cell.row, line) and contains(cell.value, line):
                    return f"{cell.value} «{line.strip()}» [{segment['id']}]"
        return "The documents do not tell it."


def _whole(question: Question, segments: Sequence[Chunk]) -> bool:
    return any(citation_supports(Citation(c.id, c.source_ref, c.content), question.cell) for c in segments)


@contextmanager
def _indexed(
    folder: Path, paths: list[str], policies: Sequence[ChunkPolicy], means: _Means, reader: LLMProvider, place: Path
) -> Iterator[dict[ChunkPolicy, _Index]]:
    """The documents cut in each way: all of them, so that no question is asked when one fails."""
    with ExitStack() as opened:
        indexes = {}
        for number, policy in enumerate(policies):
            indexes[policy] = index = _Index(place / f"index-{number}", embedding_name(means.embeddings))
            opened.callback(index.close)
            errors = ingest(
                paths, index=index, embeddings=means.embeddings, policy=policy, root=folder,
                provider=reader, model=means.settings.model, readings=means.readings,
            ).errors  # fmt: skip
            for path, why in errors.items():
                raise CompareError(f"{Path(path).name} cannot be indexed with {_name(policy)}: {why}")
        yield indexes


def _asked(question: Question, index: DocumentIndex, means: _Means) -> Answered:
    """One question; whatever goes wrong with it, the others go on."""
    search = _Search(index, means.embeddings, means.settings.retrieval_min_score)
    budget = RunBudget() if means.provider is None else new_budget(means.settings)
    found = False
    try:
        found = _whole(question, search.search(question.question))
        one = judged(question, _run(question, search, means, budget))
    except Exception as error:
        one = Answered(question, failed=one_line(f"{type(error).__name__}: {error}"))
    if search.failed is not None:
        one = Answered(question, one.run, one_line(search.failed))
    return replace(one, found=found, tokens=budget.snapshot().tokens_used)


def _run(question: Question, search: Retriever, means: _Means, budget: RunBudget) -> AgentRun:
    """A new Conversation of IRIS on a new file, where nothing is kept from the others."""
    settings = means.settings
    provider = means.provider or _Quoting(question)
    with tempfile.TemporaryDirectory(prefix="iris-compare-") as folder:
        db = Database(Path(folder) / "iris.sqlite3")
        try:
            kept = kept_in(db)
            meter = Meter(provider, settings.model)
            meter.budget = budget
            archive = ContextArchive(settings.max_tool_result_tokens)
            registry = _Registry(build_registry(kept.store, archive, kept.memory, search))
            context = ContextManager(
                means.identity, context_policy(settings), archive,
                complete=meter.complete, risk=registry.risk, profile=kept.memory.profile_text,
            )  # fmt: skip
            controller = TurnController(settings.max_turns, settings.max_seconds, settings.max_tokens)
            gate = ApprovalGate(registry, deny_all)
            loop = AgentLoop(
                provider, registry, gate, context, controller=controller, budget=budget, model=settings.model
            )
            return loop.run(question.question)
        finally:
            db.close()


# The comparison


class _Comparison:
    """The questions answered so far with each chunking, and what they come to."""

    def __init__(self, questions: list[Question], indexes: dict[ChunkPolicy, _Index]) -> None:
        self.questions = questions
        self.segments = {policy: len(index.segments) for policy, index in indexes.items()}
        self.whole = {p: {q.id for q in questions if _whole(q, index.segments)} for p, index in indexes.items()}
        self.answered: dict[ChunkPolicy, dict[str, Answered]] = {policy: {} for policy in indexes}

    @property
    def all(self) -> list[tuple[ChunkPolicy, Answered]]:
        return [(policy, one) for policy, answered in self.answered.items() for one in answered.values()]

    @property
    def expected(self) -> int:
        return len(self.questions) * len(self.answered)

    @property
    def complete(self) -> bool:
        return len(self.all) == self.expected and all(one.failed is None for _, one in self.all)

    def numbers(self, policy: ChunkPolicy) -> Numbers:
        ones = self.answered[policy].values()
        return Numbers(
            right=sum(one.right for one in ones),
            supporting=sum(one.supporting for one in ones),
            not_supporting=sum(one.not_supporting for one in ones),
            segments=self.segments[policy],
            right_and_supported=sum(one.right_and_supported for one in ones),
            unverified=sum(one.unverified for one in ones),
            whole=len(self.whole[policy]),
            found=sum(one.found for one in ones),
            tokens=sum(one.tokens for one in ones),
        )

    def lines(self) -> list[str]:
        """The numbers of each chunking, then a line for each question."""
        rows = [("", *map(_name, self.answered))]
        numbers = [asdict(self.numbers(policy)) for policy in self.answered]
        rows += [(label, *(str(of[name]) for of in numbers)) for name, label in LABELS.items()]
        asked = [("question", *map(_name, self.answered))]
        asked += [(one_line(q.id), *(self._outcome(policy, q) for policy in self.answered)) for q in self.questions]
        failed = [f"failed: {one_line(o.question.id)}, {_name(p)}: {o.failed}" for p, o in self.all if o.failed]
        legend = "after each answer, its cell: whole in a segment found, whole in one not found, or whole in none"
        return [*_columns(rows, right=True), "", *_columns(asked), legend, *failed]

    def _outcome(self, policy: ChunkPolicy, question: Question) -> str:
        one = self.answered[policy].get(question.id)
        if one is None:
            return "not asked"
        cell = "found" if one.found else "not found" if question.id in self.whole[policy] else "in none"
        if one.failed is not None:
            said = "failed"
        elif one.right:
            said = "right, supported" if one.supporting else "right, not supported"
        else:
            said = "not right"
        return f"{said}; {cell}"


def _columns(rows: list[tuple[str, ...]], right: bool = False) -> list[str]:
    widths = [max(map(len, column)) for column in zip(*rows)]
    lines = []
    for first, *others in rows:
        cells = [other.rjust(w) if right else other.ljust(w) for other, w in zip(others, widths[1:])]
        lines.append("  ".join([first.ljust(widths[0]), *cells]).rstrip())
    return lines


def _name(policy: ChunkPolicy) -> str:
    return f"{policy.strategy} {policy.size}/{policy.overlap}"


def _many(count: int, what: str) -> str:
    return f"{count} {what}{'' if count == 1 else 's'}"


class _File:
    """That of a live comparison, a new one each time: written again whole after each Run, which was paid."""

    def __init__(self, about: dict) -> None:
        self._about = about
        folder = reports.REPORTS / "chunking"
        folder.mkdir(parents=True, exist_ok=True)
        stem, number = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}", 1
        while True:
            self.path = folder / f"{stem if number == 1 else f'{stem}-{number:02d}'}-live.json"
            try:
                write_new(self.path, b"{}")
                return
            except FileExistsError:
                number += 1

    def write(self, comparison: _Comparison) -> None:
        data = self._about | {
            "complete": comparison.complete,
            "questions": [asdict(question) for question in comparison.questions],
            "policies": [
                {"policy": asdict(p), "numbers": asdict(comparison.numbers(p)), "whole": sorted(comparison.whole[p])}
                for p in comparison.answered
            ],
            "runs": [
                {
                    **{name: value for name, value in vars(one).items() if name not in ("question", "run")},
                    "policy": asdict(policy),
                    "question": one.question.id,
                    "run": None if one.run is None else run_as_dict(one.run),
                }
                for policy, one in comparison.all
            ],
        }
        write_whole(self.path, writable(json.dumps(data, ensure_ascii=False, indent=1)).encode())


def _transcriptions(path: Path) -> dict[str, dict[int, str]]:
    """The pages of each document, from `{"scheda.pdf": {"testo": "[pagina 1]\\n\\n..."}}`."""
    try:
        texts = {name: _PAGE.split(read["testo"]) for name, read in json.loads(_text_of(path)).items()}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise CompareError(f"{path.name} is not a file of transcriptions") from None
    return {
        name: {int(number): text.strip() for number, text in zip(parts[1::2], parts[2::2]) if text.strip()}
        for name, parts in texts.items()
    }


def _to_look_at(
    folder: Path, paths: list[str], readings: Readings, model: str, transcribed: dict[str, dict[int, str]]
) -> dict[str, str]:
    """The pages that are in no Reading, those transcribed put there first: by key, so each once."""
    missing: dict[str, str] = {}
    for path in paths:
        if Path(path).suffix.lower() not in MEDIA_SUFFIXES:
            continue
        name = Path(path).relative_to(folder).as_posix()
        try:
            ref = media_ref(path)
            keys = reading_keys(ref, model)
            for number, text in transcribed.get(name, {}).items():
                if number in keys:
                    readings.put(keys[number], text, model, Usage(0, 0))
            for number in choose(ref, readings=readings, model=model).to_send:
                missing.setdefault(keys[number], f"{name}, page {number}")
        except UnreadableDocument as error:
            raise CompareError(f"{name}: {error}") from None
    return missing


def _compare(given: argparse.Namespace, policies: list[ChunkPolicy], place: Path) -> int:
    questions = read_questions(given.questions)
    folder = given.folder
    if not folder.is_dir():
        raise CompareError(f"{folder} is not a folder")
    paths = found_in(folder)
    if not paths:
        raise CompareError(f"no documents in {folder}")
    there = {Path(path).relative_to(folder).as_posix() for path in paths}
    for question in questions:
        if question.cell.source_ref not in there:
            raise CompareError(f"the question {question.id} is on {question.cell.source_ref}, which is not in {folder}")

    settings = load_settings()
    identity = with_marker(load_system_prompt(str(settings.identity_path)))
    if given.live:
        means = _Means(
            settings, identity, embeddings_from_config(settings), Readings(settings.readings_path), create_provider(settings)
        )
    else:
        settings = replace(
            settings, model=reports.SIMULATED, retrieval_min_score=_SIMULATED_SCORE, max_tool_result_tokens=_SIMULATED_RESULT
        )
        means = _Means(settings, identity, WordEmbeddings(), Readings(place / "readings"), None)
    transcribed = {} if given.transcriptions is None else _transcriptions(given.transcriptions)
    pages = _to_look_at(folder, paths, means.readings, settings.model, transcribed)
    runs = len(questions) * len(policies)
    if given.live:
        model = one_line(settings.model)
        print(f"{_many(len(pages), 'page')} to be read by the model ({model})")
        print(
            f"the texts of {_many(len(paths), 'document')}, once for each of {len(policies)} chunkings, and of "
            f"{_many(len(questions), 'question')} are sent to OpenAI to be indexed ({embedding_name(means.embeddings)})"
        )
        print(f"{_many(runs, 'Run')} of the model, with the questions and the passages found", flush=True)
    elif pages:
        first, *others = pages.values()
        more = f", and of {len(others)} more" if others else ""
        raise CompareError(f"there is no transcription of {first}{more}: give them with --transcriptions")

    reader = Meter(means.provider or ScriptedProvider([ProviderError("no page is looked at")]), settings.model)
    with _indexed(folder, paths, policies, means, reader, place) as indexes:
        comparison = _Comparison(questions, indexes)
        page_tokens = reader.budget.snapshot().tokens_used
        about = {
            "at": local_now().isoformat(), "model": settings.model, "embeddings": embedding_name(means.embeddings),
            "min_score": settings.retrieval_min_score, "versions": reports.versions(), "folder": str(folder),
            "page_tokens": page_tokens,
        }  # fmt: skip
        file = _File(about) if given.live else None
        try:
            _ask_all(comparison, indexes, means, file)
        except KeyboardInterrupt:
            print("iris: interrupted, the Runs left were not done", file=sys.stderr)
        if file is not None:
            file.write(comparison)
    _show(comparison, file, page_tokens)
    return 0 if comparison.complete else 1


def _ask_all(comparison: _Comparison, indexes: dict[ChunkPolicy, _Index], means: _Means, file: _File | None) -> None:
    for policy, index in indexes.items():
        for question in comparison.questions:
            comparison.answered[policy][question.id] = one = _asked(question, index, means)
            if file is not None:
                file.write(comparison)
                done = f"{len(comparison.all)} of {comparison.expected}"
                print(f"[{done}: {one_line(question.id)}, {_name(policy)}, {one.tokens} tokens]", file=sys.stderr)


def _show(comparison: _Comparison, file: _File | None, page_tokens: int) -> None:
    print("\n".join(comparison.lines()))
    if file is None:
        print("simulated model and embeddings, tokens estimated: this comparison decides nothing")
    else:
        print(f"tokens of the pages read: {page_tokens}, apart from those of the runs")
        print(f"the runs are in {file.path}")
    if not comparison.complete:
        print(f"not complete, so it decides nothing: {len(comparison.all)} of {comparison.expected} Runs were done")


def _policies(written: list[str] | None) -> list[ChunkPolicy]:
    """Those of `--policy`, or the usual four."""
    if written is None:
        return list(POLICIES)
    found = []
    for text in written:
        parts = text.split(":")
        if len(parts) != 3 or not all(part.isdecimal() for part in parts[1:]):
            raise CompareError(f"--policy {text}: write it as strategy:size:overlap, like table:800:100")
        try:
            found.append(ChunkPolicy(int(parts[1]), int(parts[2]), parts[0]))
        except ValueError as error:
            raise CompareError(f"--policy {text}: {error}") from None
    if len(found := list(dict.fromkeys(found))) < 2:
        raise CompareError("--policy: at least two different ones are needed")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m iris.rag.compare_chunking",
        description="Compare ways of cutting the documents on questions about cells of tables. No key needed, but for --live.",
    )
    parser.add_argument("folder", type=Path, metavar="FOLDER", help="the documents")
    parser.add_argument("--questions", type=Path, required=True, metavar="FILE", help="one JSON object a line")
    parser.add_argument("--transcriptions", type=Path, metavar="FILE", help="what the pages looked at say, without --live")
    parser.add_argument(
        "--policy", action="append", metavar="STRATEGY:SIZE:OVERLAP",
        help=f"at least two, in place of {', '.join(map(_name, POLICIES))}",
    )  # fmt: skip
    parser.add_argument("--live", action="store_true", help="the configured model and embeddings: it costs money")
    given = parser.parse_args(argv)
    try:
        policies = _policies(given.policy)
        if given.live and given.transcriptions is not None:
            raise CompareError("--transcriptions is not for --live, where the model reads the pages")
        with tempfile.TemporaryDirectory(prefix="iris-compare-") as place:
            return _compare(given, policies, Path(place))
    except (CompareError, ConfigError, IndexUnusable, ProviderError, OSError, ValueError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
    except KeyboardInterrupt:
        print("iris: interrupted before any question", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
