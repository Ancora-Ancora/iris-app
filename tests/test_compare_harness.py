"""The measure of the Context of the cases, and its command."""

import itertools
import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from iris.config import load_settings
from iris.harness import deep_agent, now
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.modes import open_mode
from iris.runtime import cases, compare_harness, reports, verification
from iris.runtime.cases import CASES, CaseRunner, read_cases
from iris.runtime.compare_harness import CaseMeasure, Measured, written
from tests.test_evaluation import GOOD, RECALLS, modes_of_the_test

WITH_EARLIER = "02-memoria-tra-conversazioni"


def measured(minimal=True):
    return compare_harness.measure(read_cases(CASES), load_settings(), minimal=minimal)


@pytest.mark.parametrize("minimal", [True, False])
def test_two_measures_give_the_same_tokens(minimal):
    first, second = measured(minimal), measured(minimal)
    assert [(c.case_id, c.peak, c.total) for c in first.cases] == [(c.case_id, c.peak, c.total) for c in second.cases]
    assert len(first.cases) == 13 and first.failed == () and first.complete
    assert all(0 < c.peak <= c.total for c in first.cases)
    assert not {c.run_ref for c in first.cases} & {c.run_ref for c in second.cases}


def test_the_earlier_conversation_counts():
    files = read_cases(CASES)
    [file] = [f for f in files if f.case.id == WITH_EARLIER]
    settings = load_settings()
    runner = CaseRunner(files, open_mode(settings), settings)
    run = runner(file.case)
    sizes = runner.contexts(file.case)
    assert len(sizes) > len(run.turns)
    [seen] = compare_harness.measure([file], settings, minimal=False).cases
    assert (seen.peak, seen.total) == (max(sizes), sum(sizes))
    runner(file.case)
    assert runner.contexts(file.case) == sizes  # of the last time only


def test_the_day_of_the_measure_does_not_count(monkeypatch):
    def on(day):
        class Moved(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(*day, 12, tzinfo=tz)

        monkeypatch.setattr(now, "datetime", Moved)
        return [(c.case_id, c.peak, c.total) for c in measured().cases]

    assert on((2027, 1, 4)) == on((2026, 12, 30))  # a Monday and a Wednesday


def test_the_time_is_that_of_every_run_of_the_case(monkeypatch):
    ticks = itertools.count()
    monkeypatch.setattr(cases.time, "perf_counter", lambda: next(ticks) / 4)
    files = [f for f in read_cases(CASES) if f.case.id == WITH_EARLIER]
    [seen] = compare_harness.measure(files, load_settings(), minimal=False).cases
    assert seen.seconds == 0.5  # two Conversations, a quarter of a second each


def test_the_contexts_of_a_run_that_raises(tmp_path):
    class Interrupted(ScriptedProvider):
        def complete(self, messages, tools=None):
            if self.requests:
                raise KeyboardInterrupt
            return super().complete(messages, tools)

    (tmp_path / "caso.json").write_text(json.dumps(GOOD))
    [file] = read_cases(tmp_path)
    provider = Interrupted([calls(("recall", {"query": "x"})), answer("never")])
    runner = CaseRunner([file], open_mode(load_settings()), load_settings(), provider)
    with pytest.raises(KeyboardInterrupt):
        runner(file.case)
    assert len(runner.contexts(file.case)) == 2


def test_a_case_that_does_not_pass_is_not_measured(tmp_path):
    (tmp_path / "caso.json").write_text(json.dumps(GOOD | {"expectations": {"contains": ["ore 25"]}}))
    result = compare_harness.measure(read_cases(tmp_path), load_settings(), minimal=False)
    [line] = result.failed
    assert result.cases == () and GOOD["id"] in line and "not in the answer: 'ore 25'" in line


# the command and its report


@pytest.fixture
def out(tmp_path):
    """The file of `--out`, with the report of another time."""
    path = tmp_path / "out" / "migration.md"
    path.parent.mkdir()
    path.write_bytes(b"what was there\r\n")
    return path


def untouched(out):
    return out.read_bytes() == b"what was there\r\n" and list(out.parent.iterdir()) == [out]


def command(out):
    return compare_harness.main(["--out", str(out)])


def the_only_case(monkeypatch, folder, **change):
    (folder / "caso.json").write_text(json.dumps(GOOD | {"id": "un-caso"} | change))
    monkeypatch.setattr(compare_harness, "CASES", folder)


def test_both_harnesses(out, capsys):
    assert command(out) == 0
    printed, text = capsys.readouterr().out, out.read_text(encoding="utf-8")
    assert str(out) in printed.splitlines()[-1]
    found = [report for _, report in reports.latest(reports.REPORTS)]
    assert sorted(report.harness for report in found) == ["deepagents", "minimal"]  # the Runs thrown away are in none
    runs = {(r.harness, a.result.case_id): a.run.run_id[:8] for r in found for a in r.attempts}
    minimal, complete = measured(True).cases, measured(False).cases
    assert len(minimal) == 13
    for less, more in zip(minimal, complete, strict=True):
        [line] = [l for l in printed.splitlines() if less.case_id in l]
        assert f"peak {less.peak} and {more.peak} (0)" in line and f"total {less.total} and {more.total} (0)" in line
        assert all(float(seconds) > 0 for seconds in re.search(r"([0-9.]+) and ([0-9.]+) s$", line).groups())
        pair = f"`{runs['minimal', less.case_id]}`, `{runs['deepagents', less.case_id]}`"
        row = f"| {less.case_id} | {less.peak} | {more.peak} | 0 | {less.total} | {more.total} | 0 | {pair} |"
        assert row in text
    ids = re.findall(r"`([0-9a-f]{8})`", text)
    assert sorted(ids) == sorted(runs.values())
    for start in ids:
        assert verification.main(["--trace", start]) == 0
    assert "The measure shows no advantage." in text


def made_up(*values):
    cases = [CaseMeasure(f"caso-{n}", peak, total, 0.5, f"{n:032x}") for n, (peak, total) in enumerate(values)]
    return Measured(Path("report.json"), tuple(cases), (), True)


BASE = ((100, 300), (200, 500))


@pytest.mark.parametrize("complete", [
    BASE, ((100, 301), (200, 500)), ((90, 300), (200, 501)), ((90, 310), (200, 500)),
], ids=["equal", "higher", "mixed", "mixed in one case"])  # fmt: skip
def test_the_conclusion_without_an_advantage(complete):
    text = written(made_up(*BASE), made_up(*complete), None)
    assert "The measure shows no advantage." in text and "fewer" not in text
    for capability in ("skills", "files", "plan", "external Tools"):
        assert capability in text


def test_the_conclusion_with_an_advantage():
    text = written(made_up(*BASE), made_up((90, 280), (200, 500)), None)
    assert "no advantage" not in text
    conclusion = text.split("## Conclusion")[1]
    assert "fewer" in conclusion
    assert "caso-0: peak 100 and 90 (-10)" in conclusion and "total 300 and 280 (-20)" in conclusion
    assert "caso-1" not in conclusion


def test_the_values_of_before_are_beside_those_of_now():
    before = {"commit": "abc1234", "harness": "minimal", "cases": {"caso-0": {"peak": 99, "total": 300}}}
    text = written(made_up(*BASE), made_up(*BASE), before)
    assert "abc1234" in text and "| caso-0 | 99 | 100 | 300 | 300 |" in text
    assert text.count("caso-1") == 2  # not among those of before: only in the tokens and in the times
    assert "abc1234" not in written(made_up(*BASE), made_up(*BASE), None)


def said_of_before(peak):
    """What the report says between the values of before, with this peak, and their table."""
    before = {"commit": "abc1234", "harness": "minimal", "cases": {"caso-0": {"peak": peak, "total": 300}}}
    text = written(made_up(*BASE), made_up(*BASE), before)
    return text.split("## Before the migration")[1].split("| Case |")[0]


def test_equal_values_of_before_need_no_explanation():
    said = said_of_before(100)
    assert "They are the same." in said
    assert "UTC" not in said and "by itself" not in said


def test_different_values_of_before_are_not_laid_on_the_harness():
    said = said_of_before(99)
    assert "They are not the same" in said
    for condition in ("UTC", "identity", "default settings", "not by itself due to the harness"):
        assert condition in said


def test_the_report_says_what_its_values_depend_on():
    measured_part = written(made_up(*BASE), made_up(*BASE), None).split("## What is measured")[1].split("## Tokens")[0]
    [sentence] = [line for line in measured_part.split(". ") if "the same at each run" in line]
    for condition in ("same cases", "same Mode", "Identity", "Skills", "same `IRIS_*` settings"):
        assert condition in sentence
    assert "SOUL.md" not in sentence


def test_a_case_that_fails(monkeypatch, tmp_path, out, capsys):
    the_only_case(monkeypatch, tmp_path, expectations={"contains": ["ore 25"]})
    assert command(out) == 1
    err = capsys.readouterr().err
    assert "un-caso" in err and "ore 25" in err and untouched(out)


def test_the_tools_are_those_of_the_mode(monkeypatch, tmp_path, out, capsys):
    modes_of_the_test(monkeypatch, tmp_path)
    monkeypatch.setenv("IRIS_MODE", "vuota")
    the_only_case(monkeypatch, tmp_path, **RECALLS)
    assert command(out) == 1
    assert "tools_used" in capsys.readouterr().err and untouched(out)


def test_an_unknown_mode(monkeypatch, out, capsys):
    monkeypatch.setenv("IRIS_MODE", "ufficio")
    assert command(out) == 1
    seen = capsys.readouterr()
    [line] = seen.err.splitlines()
    assert line.startswith("iris: ") and "no mode is named ufficio" in line and seen.out == "" and untouched(out)


def test_a_case_that_cannot_be_read(monkeypatch, tmp_path, out, capsys):
    the_only_case(monkeypatch, tmp_path, script=[])
    assert command(out) == 1
    assert "caso.json" in capsys.readouterr().err and untouched(out)


def test_a_case_that_fails_on_one_harness_only(monkeypatch, tmp_path, out, capsys):
    def broken(*args, **kwargs):
        raise RuntimeError("made to fail")

    the_only_case(monkeypatch, tmp_path)
    monkeypatch.setattr(deep_agent, "build_deep_agent", broken)
    assert command(out) == 1
    [line] = [l for l in capsys.readouterr().err.splitlines() if "un-caso" in l]
    assert "deepagents" in line and "minimal" not in line and "made to fail" in line and untouched(out)


@pytest.mark.parametrize("before", [0, 1], ids=["in the run thrown away", "while measuring"])
def test_interrupted(monkeypatch, tmp_path, out, capsys, before):
    build, built = deep_agent.build_deep_agent, []

    def interrupted(*args, **kwargs):
        if len(built) == before:
            raise KeyboardInterrupt
        built.append(1)
        return build(*args, **kwargs)

    the_only_case(monkeypatch, tmp_path)
    monkeypatch.setattr(deep_agent, "build_deep_agent", interrupted)
    assert command(out) == 1
    assert "interrupted" in capsys.readouterr().err and untouched(out)


@pytest.mark.parametrize("name", ["missing/migration.md", "folder"])
def test_where_it_cannot_be_written(monkeypatch, tmp_path, capsys, name):
    the_only_case(monkeypatch, tmp_path)
    place = tmp_path / "out"
    (place / "folder").mkdir(parents=True)
    assert command(place / name) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert str(place / name) in line
    assert list(place.rglob("*")) == [place / "folder"]
