"""The suite command, `agent_hello --verify` and the demos of the verification."""

import io
import json
from datetime import datetime, timezone

import pytest

from iris import agent_hello, demo_verifica
from iris.harness import gateway
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.config import load_settings
from iris.kept import open_kept
from iris.runtime import reports, verification
from iris.schemas.llm import LLMResponse, Usage
from tests.test_evaluation import GOOD, RECALLS, modes_of_the_test


def written():
    return [report for _, report in reports.latest(reports.REPORTS)]


@pytest.fixture
def model(monkeypatch, registry_snapshot):
    def use(*steps):
        provider = ScriptedProvider(steps)
        gateway.register_provider("scripted", lambda settings: provider)
        monkeypatch.setenv("IRIS_PROVIDER", "scripted"), monkeypatch.setenv("IRIS_MODEL", "m")
        return provider

    return use


def folder(tmp_path, **change):
    (tmp_path / "caso.json").write_text(json.dumps(GOOD | change))
    return ["--dir", str(tmp_path)]


def test_the_suite_without_a_key(capsys):
    assert verification.main([]) == 0
    out = capsys.readouterr().out
    assert "13 of 13 cases passed" in out and out.count("\npassed") + out.startswith("passed") == 13 and "tokens" in out
    assert out.splitlines()[0] == "model simulated, harness deepagents, mode personal, 13 cases"
    [report] = written()
    assert (report.model, report.complete, report.passed, report.total) == ("simulated", True, 13, 13)
    assert report.mode == "personal" and report.other_tokens == 45 and "python" in report.versions  # an earlier Conversation, and the judge
    assert open_kept(load_settings(env_file=None)).runs.latest() == []


def test_the_minimal_harness(capsys):
    assert verification.main(["--minimal"]) == 0
    out = capsys.readouterr().out
    assert "13 of 13 cases passed" in out and out.splitlines()[0] == "model simulated, harness minimal, mode personal, 13 cases"
    assert written()[0].harness == "minimal"


def test_each_report_names_its_harness(tmp_path, capsys):
    verification.main([*folder(tmp_path), "--minimal"])
    capsys.readouterr()
    verification.main(folder(tmp_path))
    assert capsys.readouterr().out.splitlines()[0] == "model simulated, harness deepagents, mode personal, 1 cases"
    assert [report.harness for report in written()] == ["deepagents", "minimal"]


def test_a_broken_case(tmp_path, capsys):
    where = folder(tmp_path, expectations={"contains": ["ore 25"], "tools_used": ["recall"]}, kind="both")
    assert verification.main(where) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "score 0.00" in out and "contains: not in the answer: 'ore 25'" in out and "0 of 1" in out
    assert "result: not passed, path: not passed" in out
    assert verification.main(folder(tmp_path)) == 0
    assert [r.passed for r in written()] == [1, 0]


def test_the_suite_in_the_configured_mode(monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "professional")
    assert verification.main([]) == 0
    out = capsys.readouterr().out
    assert "mode professional, 13 cases" in out.splitlines()[0] and "13 of 13 cases passed" in out
    assert written()[0].mode == "professional"


def test_the_live_model_is_offered_the_tools_of_the_mode(model, monkeypatch, tmp_path, capsys):
    modes_of_the_test(monkeypatch, tmp_path)
    monkeypatch.setenv("IRIS_MODE", "vuota")
    provider = model(answer("y"))
    assert verification.main([*folder(tmp_path), "--live"]) == 0
    messages, tools = provider.requests[0]
    assert "UFFICIO" in str(messages[0]) and "recall" not in str(tools)


def one_line_of_error(capsys):
    seen = capsys.readouterr()
    [line] = seen.err.splitlines()
    assert line.startswith("iris: ") and seen.out == "" and written() == []
    return line


def test_an_unknown_mode(monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "ufficio")
    assert verification.main([]) == 1
    assert "no mode is named ufficio" in one_line_of_error(capsys)


def test_a_case_with_an_unknown_mode_stops_every_case(tmp_path, capsys):
    folder(tmp_path)
    (tmp_path / "z.json").write_text(json.dumps(GOOD | {"id": "z", "mode": "ufficio"}))
    assert verification.main(["--dir", str(tmp_path)]) == 1
    assert "z.json: mode: no mode is named ufficio" in one_line_of_error(capsys)


def test_a_case_that_cannot_be_checked(tmp_path, capsys):
    assert verification.main(folder(tmp_path, expectations={"qualita": "la risposta deve essere buona"})) == 1
    seen = capsys.readouterr()
    assert "caso.json" in seen.err and "qualita" in seen.err and written() == []


def test_live(model, tmp_path, capsys):
    provider = model(LLMResponse("y", [], Usage(7, 1), "stop"))
    assert verification.main([*folder(tmp_path, script=["mai usato"]), "--live"]) == 0
    [report] = written()
    assert report.model == "m" and report.input_tokens == 7 and len(provider.requests) == 1
    assert "model m" in capsys.readouterr().out


def test_live_without_a_key(capsys):
    assert verification.main(["--live"]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err and written() == []


def test_interrupted(model, tmp_path, capsys):
    class Interrupted(ScriptedProvider):
        def complete(self, messages, tools=None):
            if self.requests:
                raise KeyboardInterrupt
            return super().complete(messages, tools)

    provider = Interrupted([answer("y")])
    model()
    gateway.register_provider("scripted", lambda settings: provider)
    folder(tmp_path)
    (tmp_path / "z.json").write_text(json.dumps(GOOD | {"id": "z"}))
    assert verification.main(["--dir", str(tmp_path), "--live"]) == 1
    [report] = written()
    assert not report.complete and report.total == 1


def test_interrupted_inside_the_judge(model, tmp_path, capsys):
    class Interrupted(ScriptedProvider):
        def complete(self, messages, tools=None):
            if self.requests:
                raise KeyboardInterrupt
            return super().complete(messages, tools)

    model()
    gateway.register_provider("scripted", lambda settings: Interrupted([answer("y")]))
    assert verification.main([*folder(tmp_path, expectations={"judge": "x"}), "--live"]) == 1
    [report] = written()
    assert not report.complete and report.attempts[0].run is not None and report.input_tokens == 10
    assert not report.attempts[0].result.passed and "interrupted" in report.attempts[0].result.notes[0]


def test_each_judgement_spends_the_budget_of_its_run(model, monkeypatch, tmp_path, capsys):
    verdict = json.dumps({"verdicts": [{"criterion": "judge", "passed": True, "reason": "sì"}]})
    model(*[answer("y"), answer(verdict)] * 3)
    monkeypatch.setenv("IRIS_BUDGET_MAX_TOKENS", "31")
    for number in range(3):
        case = GOOD | {"id": f"c{number}", "expectations": {"judge": "x"}}
        (tmp_path / f"{number}.json").write_text(json.dumps(case))
    assert verification.main(["--dir", str(tmp_path), "--live"]) == 0
    assert written()[0].other_tokens == 45
    monkeypatch.setenv("IRIS_BUDGET_MAX_TOKENS", "15")
    model(*[answer("y"), answer(verdict)] * 3)
    assert verification.main(["--dir", str(tmp_path), "--live"]) == 1


def test_summaries_are_in_the_tokens(model, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "0"), monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
    provider = model(calls(("save_note", {"content": "Latte"})), answer("Breve."), answer("y"))
    verification.main([*folder(tmp_path), "--live"])
    [report] = written()
    assert report.input_tokens + report.output_tokens + report.other_tokens == 15 * len(provider.requests) == 45


def test_the_output_is_closed(monkeypatch):
    class Closed(io.StringIO):
        def write(self, text):
            raise BrokenPipeError

    monkeypatch.setattr("sys.stdout", Closed())
    assert verification.main([]) == 0
    assert written()[0].passed == 13


def test_the_last_to_end_is_the_first(monkeypatch, capsys):
    ends = iter([datetime(2026, 12, 23, 13, tzinfo=timezone.utc)])
    monkeypatch.setattr(verification, "local_now", lambda: next(ends))
    verification.main([])  # asks the time once, at its end
    assert written()[0].at.hour == 13


def test_one_run_of_the_reports(capsys):
    verification.main([])
    ran = written()[0].attempts[3].run
    capsys.readouterr()
    assert verification.main(["--trace", ran.run_id[:8]]) == 0
    out = capsys.readouterr().out
    assert "call: search_web" in out and "call: save_note" in out and "turn 3" in out
    assert verification.main(["--trace", "zzz"]) == 1
    assert "no run begins with zzz" in capsys.readouterr().err


def test_declared_but_not_done(model, capsys):
    model(calls(("save_note", {"content": ""})), answer("Fatto. [GOAL_COMPLETE]"))
    assert agent_hello.main(["--verify", "Salva"]) == 0
    seen = capsys.readouterr()
    assert seen.out == "Fatto.\n" and "verification: verification_failed" in seen.err and "- save_note: failed" in seen.err


@pytest.mark.parametrize("options,asked", [(["--verify"], True), ([], False)])
def test_the_marker_is_asked_only_to_verify(model, capsys, options, asked):
    provider = model(answer("Fatto. [GOAL_COMPLETE]"))
    agent_hello.main([*options, "Uno"])
    assert ("GOAL_COMPLETE" in str(provider.requests[0][0])) is asked
    assert ("verification: completed" in capsys.readouterr().err) is asked


def test_demo_of_the_path(capsys):
    assert demo_verifica.main(["percorso"]) == 0
    out = capsys.readouterr().out
    assert "result: passed" in out and "path: not passed" in out and "score: 0.50" in out


def test_demo_of_the_completion(capsys):
    assert demo_verifica.main(["completamento"]) == 0
    out = capsys.readouterr().out
    outcomes = [line.split(": ")[1] for line in out.splitlines() if line.startswith("outcome")]
    assert outcomes == ["verification_failed", "verification_failed", "incomplete", "verification_failed", "completed"]
    assert [line[-1] for line in out.splitlines() if line.startswith("requests to the judge")] == list("00011")
