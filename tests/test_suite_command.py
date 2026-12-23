"""The suite command, `agent_hello --verify` and the demos of the verification."""

import json

import pytest

from iris import agent_hello, demo_verifica
from iris.harness import gateway
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.config import load_settings
from iris.kept import open_kept
from iris.runtime import reports, verification
from iris.schemas.llm import LLMResponse, Usage
from tests.test_evaluation import GOOD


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
    assert "6 of 6 cases passed" in out and out.count("\npassed") + out.startswith("passed") == 6 and "tokens" in out
    [report] = written()
    assert (report.model, report.complete, report.passed, report.total) == ("simulated", True, 6, 6)
    assert report.other_tokens == 45 and "python" in report.versions  # an earlier Conversation, and the judge
    assert open_kept(load_settings(env_file=None)).runs.latest() == []


def test_a_broken_case(tmp_path, capsys):
    where = folder(tmp_path, expectations={"contains": ["ore 25"], "tools_used": ["recall"]}, kind="both")
    assert verification.main(where) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "score 0.00" in out and "contains: not in the answer: 'ore 25'" in out and "0 of 1" in out
    assert "result: not passed, path: not passed" in out
    assert verification.main(folder(tmp_path)) == 0
    assert [r.passed for r in written()] == [1, 0]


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
