"""The measure of the Context of the cases, and its command."""

import itertools
import json
import re
from datetime import datetime

import pytest

from iris.config import load_settings
from iris.harness import now
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.runtime import cases, compare_harness, reports
from iris.runtime.cases import CASES, CaseRunner, read_cases
from tests.test_evaluation import GOOD

WITH_EARLIER = "02-memoria-tra-conversazioni"


def measured():
    return compare_harness.measure(read_cases(CASES), load_settings())


def test_two_measures_give_the_same_tokens():
    first, second = measured(), measured()
    assert [(c.case_id, c.peak, c.total) for c in first.cases] == [(c.case_id, c.peak, c.total) for c in second.cases]
    assert len(first.cases) == 7 and first.failed == () and first.complete
    assert all(0 < c.peak <= c.total for c in first.cases)
    assert not {c.run_ref for c in first.cases} & {c.run_ref for c in second.cases}


def test_the_earlier_conversation_counts():
    files = read_cases(CASES)
    [file] = [f for f in files if f.case.id == WITH_EARLIER]
    settings = load_settings()
    runner = CaseRunner(files, load_system_prompt(str(settings.identity_path)), settings)
    run = runner(file.case)
    sizes = runner.contexts(file.case)
    assert len(sizes) > len(run.turns)
    [seen] = compare_harness.measure([file], settings).cases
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
    [seen] = compare_harness.measure(files, load_settings()).cases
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
    runner = CaseRunner([file], "Sei IRIS.", load_settings(), provider)
    with pytest.raises(KeyboardInterrupt):
        runner(file.case)
    assert len(runner.contexts(file.case)) == 2


def test_a_case_that_does_not_pass_is_not_measured(tmp_path):
    (tmp_path / "caso.json").write_text(json.dumps(GOOD | {"expectations": {"contains": ["ore 25"]}}))
    result = compare_harness.measure(read_cases(tmp_path), load_settings())
    [line] = result.failed
    assert result.cases == () and GOOD["id"] in line and "not in the answer: 'ore 25'" in line


def test_the_command(capsys):
    assert compare_harness.main([]) == 0
    out = capsys.readouterr().out
    [(_, report)] = reports.latest(reports.REPORTS)
    runs = {a.result.case_id: a.run.run_id[:8] for a in report.attempts}
    expected = measured().cases
    for case in expected:
        [line] = [l for l in out.splitlines() if case.case_id in l]
        assert str(case.peak) in line and str(case.total) in line and runs[case.case_id] in line
        assert float(re.search(r"([0-9.]+) s,", line)[1]) > 0
    assert len(expected) == 7
