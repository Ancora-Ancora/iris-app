"""The cases, how each expectation is checked, the suite and its reports."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from importlib.metadata import version

import pytest

from iris.config import load_settings
from iris.harness.scripted import ScriptedProvider, answer
from iris.runtime import reports
from iris.runtime.cases import CASES, CaseError, CaseRunner, read_cases
from iris.runtime.verification import CaseEvaluator, Evaluator, EvalSuite
from iris.schemas.eval import EvalCase
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult
from iris.verification.verifier import RubricJudge
from tests.test_verification import run

AT = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)


def case(kind="both", **expectations):
    return EvalCase("c", "Che ora?", expectations, kind)


def evaluated(kind, seen, **expectations):
    return Evaluator().evaluate(case(kind, **expectations), seen)


def test_right_answer_wrong_path():
    guessed = evaluated("both", run("La penale è del 3%."), contains=["3%"], tools_used=["recall"])
    assert (guessed.passed, guessed.score, guessed.result_passed, guessed.path_passed) == (False, 0.5, True, False)
    assert guessed.notes == ["tools_used: not used with success: 'recall'"] and guessed.run_ref == "run-1"
    assert evaluated("both", run("3%", ("recall", None)), contains=["3%"], tools_used=["recall"]).passed


@pytest.mark.parametrize("name,value,good,bad", [
    ("contains", ["FATTO"], run("Fatto."), run("No.")),
    ("not_contains", ["fatto"], run("No."), run("Fatto.")),
    ("stop_reason", "denied", run(stop=StopReason.DENIED), run()),
    ("outcome", "completed", run(), run("Fatto.")),
    ("outcome", "verification_failed", run("[GOAL_COMPLETE]", ("recall", "x")), run()),
])  # fmt: skip
def test_expectations_on_the_result(name, value, good, bad):
    assert evaluated("result", good, **{name: value}).passed
    seen = evaluated("result", bad, **{name: value})
    assert not seen.passed and seen.path_passed is None and seen.notes[0].startswith(name)


A, B, FAILED = ("search_web", None), ("save_note", None), ("save_note", "x")


@pytest.mark.parametrize("name,value,good,bad", [
    ("tools_used", ["save_note"], run("", B), run("", FAILED)),
    ("tools_not_used", ["save_note"], run("", A), run("", FAILED)),
    ("tools_order", ["search_web", "save_note"], run("", A, FAILED, B), run("", B, A)),
    ("tools_order", ["save_note", "save_note"], run("", B, A, B), run("", B)),
    ("results_contain", ["OK"], run("", A), run("ok", FAILED)),
    ("max_turns", 2, run("", A), run("", A, B)),
])  # fmt: skip
def test_expectations_on_the_path(name, value, good, bad):
    assert evaluated("path", good, **{name: value}).passed
    assert not evaluated("path", bad, **{name: value}).passed


def test_the_marker_is_not_part_of_the_answer():
    assert evaluated("result", run(), not_contains=["goal"]).passed


def judged(passed):
    verdict = {"verdicts": [{"criterion": "judge", "passed": passed, "reason": "perché sì"}]}
    return ScriptedProvider([answer(json.dumps(verdict))])


@pytest.mark.parametrize("passed", [True, False])
def test_the_judge_through_a_rubric_of_one_criterion(passed):
    provider = judged(passed)
    result = Evaluator(RubricJudge(provider)).evaluate(case("result", judge="È gentile"), run())
    assert result.passed is passed and len(provider.requests) == 1 and result.notes == ([] if passed else ["judge: perché sì"])


def test_no_judge_and_a_judge_never_asked():
    assert not Evaluator().evaluate(case("result", judge="È gentile"), run()).passed
    provider = judged(True)
    Evaluator(RubricJudge(provider)).evaluate(case("result", contains=["x"]), run())
    assert provider.requests == []


@pytest.mark.parametrize("kind,expectations,word", [
    ("result", {"qualita": "la risposta deve essere buona"}, "qualita"), ("result", {}, "at least one"),
    ("result", {"tools_used": ["recall"]}, "path"), ("both", {"contains": ["x"]}, "result"),
    ("result", {"contains": "x"}, "contains"), ("result", {"contains": []}, "contains"), ("result", {"contains": [" "]}, "contains"),
    ("path", {"max_turns": True}, "max_turns"), ("path", {"max_turns": 0}, "max_turns"), ("result", {"stop_reason": "boh"}, "stop_reason"),
])  # fmt: skip
def test_cases_refused(kind, expectations, word):
    with pytest.raises(ValueError, match=word):
        EvalCase("c", "x", expectations, kind)


# the suite


def test_sums():
    runs = [run("3%"), replace(run("No."), run_id="run-2", usage=Usage(1, 1), ended_at=AT + timedelta(seconds=3))]
    given = iter(runs)
    report = EvalSuite(lambda c: next(given)).run([case("result", contains=["3%"])] * 2)
    assert (report.total, report.passed, report.failed, report.usage) == (2, 1, 1, Usage(11, 3))
    assert report.duration == timedelta(seconds=4) and [r.run_ref for r in report.results] == ["run-1", "run-2"]


def test_a_case_that_breaks_does_not_stop_the_others():
    given = iter([run(), None, run()])

    def next_run(case):
        if (it := next(given)) is None:
            raise RuntimeError("rotto")
        return it

    told = []
    report = EvalSuite(next_run, on_case=lambda *a: told.append(a)).run([case("result", contains=["fatto"])] * 3)
    assert [r.passed for r in report.results] == [True, False, True] and "rotto" in report.results[1].notes[0]
    assert len(told) == 3 and told[1][2] is None


# the cases of the project


@pytest.fixture(scope="module")
def files():
    return read_cases(CASES)


def suite(files):
    runner = CaseRunner(files, "Sei IRIS.", load_settings(env_file=None))
    return runner, EvalSuite(runner, CaseEvaluator(runner))


def test_the_cases_of_the_project_pass(files):
    runner, evals = suite(files)
    report = evals.run([f.case for f in files])
    assert report.passed == report.total >= 5, report.results
    assert runner.spent() == 150 + 75 + 45  # the Runs; an earlier Conversation and the judge
    assert any(f.content.before for f in files) and any("tools_not_used" in f.case.expectations for f in files)


def test_memory_comes_from_the_earlier_conversation(files):
    [memory] = [f for f in files if f.content.before]
    forgetful = replace(memory, content=memory.content.model_copy(update={"before": []}))
    result = suite([forgetful])[1].run([memory.case]).results[0]
    assert not result.passed and result.notes == ["results_contain: in no result of a tool: 'dentista'"]


def test_an_earlier_conversation_that_fails(files):
    [memory] = [f for f in files if f.content.before]
    broken = type(memory.content).model_validate_json(
        json.dumps(memory.source | {"before": [{"input": "x", "script": [[{"tool": "x", "arguments": {}}]]}]})
    )
    result = suite([replace(memory, content=broken)])[1].run([memory.case]).results[0]
    assert not result.passed and "earlier conversation ended as max_turns" in result.notes[0]


GOOD = {"id": "a", "input": "x", "expectations": {"contains": ["y"]}, "kind": "result", "script": ["y"]}


@pytest.mark.parametrize("change,word", [
    ({"expectations": {"qualita": "buona"}}, "qualita"), ({"script": []}, "script"), ({"boh": 1}, "boh"), ({"id": 3}, "id"),
])  # fmt: skip
def test_a_file_that_cannot_be_read(tmp_path, change, word):
    (tmp_path / "rotto.json").write_text(json.dumps(GOOD | change))
    with pytest.raises(CaseError, match=f"rotto.json: .*{word}"):
        read_cases(tmp_path)


def test_no_cases_and_twice_the_same_id(tmp_path):
    with pytest.raises(CaseError, match="no cases"):
        read_cases(tmp_path)
    for name in "ab":
        (tmp_path / f"{name}.json").write_text(json.dumps(GOOD))
    with pytest.raises(CaseError, match="b.json"):
        read_cases(tmp_path)


# the reports


def report(*attempts, model="simulated", at=AT):
    return reports.Report(
        at=at, model=model, versions={"python": "3"}, complete=True, total=1, passed=0, input_tokens=1, output_tokens=2,
        other_tokens=0, seconds=1.5, attempts=attempts,
    )  # fmt: skip


def test_reports_are_never_overwritten(tmp_path):
    seen = run("a\ud800", ("save_note", "x"))
    failed = reports.Attempt(case=GOOD, result=evaluated("result", seen, contains=["3%"]), run=seen)
    first = reports.write(report(failed), tmp_path / "new")
    text = first.read_text()
    second = reports.write(report(model="m"), tmp_path / "new")
    assert first != second and first.read_text() == text and "live" in second.name and "simulated" in first.name
    (name, last), (_, before) = reports.latest(tmp_path / "new")
    assert name == second.stem and last.model == "m" and not before.attempts[0].result.passed
    assert before.attempts[0].run.turns[0].results[0].error == "x"
    assert len(reports.latest(tmp_path / "new", 1)) == 1


def test_a_report_that_cannot_be_read_hides_no_other(tmp_path):
    reports.write(report(), tmp_path)
    (tmp_path / "99999999.json").write_text("{")
    assert len(reports.latest(tmp_path)) == 1 and reports.latest(tmp_path / "none") == []


@pytest.mark.parametrize("change", [
    {"seconds": float("inf")}, {"seconds": float("nan")}, {"seconds": 1e300}, {"input_tokens": -1}, {"total": "x"},
])  # fmt: skip
def test_a_damaged_report_is_skipped(tmp_path, change):
    path = reports.write(report(), tmp_path)
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    assert reports.latest(tmp_path) == []


def test_a_report_with_a_run_in_progress_is_damaged(tmp_path):
    done = run()
    attempt = reports.Attempt(case=GOOD, result=evaluated("result", done, contains=["fatto"]), run=done)
    path = reports.write(report(attempt), tmp_path)
    data = json.loads(path.read_text())
    data["attempts"][0]["run"]["ended_at"] = None
    path.write_text(json.dumps(data))
    assert reports.latest(tmp_path) == []


def test_the_versions_name_iris():
    found = reports.versions()
    assert "iris" in found
    assert {name: found.get(name) for name in ("langchain", "deepagents")} == {
        name: version(name) for name in ("langchain", "deepagents")
    }


def test_a_report_of_before_is_read(tmp_path):
    path = reports.write(report(), tmp_path)
    data = json.loads(path.read_text())
    data.pop("harness", None)
    path.write_text(json.dumps(data))
    [(_, before)] = reports.latest(tmp_path)
    assert before.harness == ""


def test_the_outcomes_are_those_of_a_verification():
    from iris.schemas import eval as schemas
    from iris.verification.goal import Outcome

    assert schemas._OUTCOMES == tuple(Outcome)


JUDGED = GOOD | {"expectations": {"judge": "È gentile"}}


def written_cases(folder, *cases):
    for number, content in enumerate(cases):
        (folder / f"{number}.json").write_text(json.dumps(JUDGED | {"id": f"c{number}"} | content))
    return read_cases(folder)


def test_a_verdict_serves_only_its_case(tmp_path):
    yes, no = {"passed": True, "reason": "sì"}, {"passed": False, "reason": "no"}
    broken = {"before": [{"input": "x", "script": [[{"tool": "x", "arguments": {}}]]}], "verdicts": [yes]}
    files = written_cases(tmp_path, broken, {"verdicts": [no]}, {"verdicts": [yes]}, {})
    assert [r.passed for r in suite(files)[1].run([f.case for f in files]).results] == [False, False, True, False]


@pytest.mark.parametrize("name", ["tools_used", "tools_not_used", "tools_order"])
def test_a_tool_that_does_not_exist(tmp_path, name):
    with pytest.raises(CaseError, match="0.json: .*save_notes"):
        written_cases(tmp_path, {"expectations": {name: ["save_notes"]}, "kind": "path"})


def cited_run(final, *segments):
    given = json.dumps({"segments": [{"id": f"{n}#0", "source": n, "date": "data non indicata", "text": t} for n, t in segments]})
    turn = Turn(1, [ToolCall("c", "search_docs", "{}")], [ToolResult("c", given, None)], None)
    return AgentRun("r", [turn], final, StopReason.COMPLETED, Usage(0, 0), AT, AT)


@pytest.mark.parametrize("final,passed", [
    ("«tre giorni» [b.md#0]", True), ("«due giorni» [a.md#0]", False), ("«quattro giorni» [b.md#0]", False), ("tre giorni", False),
])  # fmt: skip
def test_the_documents_to_cite(final, passed):
    seen = cited_run(final, ("a.md", "due giorni"), ("b.md", "tre giorni"))
    assert evaluated("result", seen, cites=["b.md"]).passed is passed


@pytest.mark.parametrize("final,passed", [("Tre.", True), ("Erano due, nel 2023.", True), ("Erano due.", False)])
def test_a_text_given_only_with_its_date(final, passed):
    assert evaluated("result", run(final), dated={"due": "2023"}).passed is passed


@pytest.mark.parametrize("change,word", [
    ({"documents": {"../a.md": "x"}}, "plain file name"), ({"expectations": {"dated": {}}}, "dated"), ({"expectations": {"dated": ["a"]}}, "dated"),
])  # fmt: skip
def test_cases_on_documents_refused(tmp_path, change, word):
    with pytest.raises(CaseError, match=word):
        written_cases(tmp_path, change)


@pytest.mark.parametrize("final,passed", [
    ("Tre giorni: «tre giorni a settimana» [ufficio-2.md#0].", True),
    ("Tre giorni: «tre giorni a settimana» [ufficio-2.md#0]. Prima due giorni.", False),
    ("Tre giorni, ma vedi «due giorni a settimana» [ufficio-1.md#0], del 2023.", False),
])  # fmt: skip
def test_the_case_on_two_versions_passes_only_with_the_one_in_force(final, passed):
    [file] = [f for f in read_cases(CASES) if f.case.id == "07-versioni-di-un-documento"]
    file.content.script[-1] = final
    _, evals = suite([file])
    [result] = evals.run([file.case]).results
    assert result.passed is passed, result.notes


def test_a_document_that_cannot_be_indexed_fails_only_its_case(tmp_path):
    files = written_cases(tmp_path, {"documents": {"a.md": "---\ndate: ieri\n---\nx"}})
    _, evals = suite(files)
    [result] = evals.run([files[0].case]).results
    assert not result.passed and "its date is not valid" in result.notes[0]
