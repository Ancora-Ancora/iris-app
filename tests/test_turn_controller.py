from datetime import datetime, timedelta

import pytest

from iris.harness.scripted import FakeClock
from iris.harness.turn_controller import Stop, TurnController, limit_sentence
from iris.schemas.llm import Usage
from iris.schemas.run import AgentRun, StopReason, Turn

START = datetime(2026, 12, 18, 9, 0, 0)


def make_run(turns: int = 0, usage: Usage = Usage(0, 0)) -> AgentRun:
    ts = [Turn(i, [], [], None) for i in range(turns)]
    return AgentRun("r", ts, None, None, usage, START, None)


def test_defaults_only_limit_turns():
    c = TurnController()
    assert c.check(make_run(7, Usage(10**9, 10**9))) is None
    assert c.check(make_run(8)) == Stop(StopReason.MAX_TURNS, "limit of 8 turns")


def test_max_turns_alone():
    c = TurnController(max_turns=2)
    assert c.check(make_run(1)) is None
    assert c.check(make_run(2)) == Stop(StopReason.MAX_TURNS, "limit of 2 turns")


def test_max_seconds_alone():
    clock = FakeClock(START)
    c = TurnController(max_seconds=30, clock=clock)
    clock.advance(29)
    assert c.check(make_run(1)) is None
    clock.advance(1)
    assert c.check(make_run(1)) == Stop(StopReason.MAX_TIME, "limit of 30 seconds")


def test_max_tokens_alone():
    c = TurnController(max_tokens=1000)
    assert c.check(make_run(1, Usage(900, 99))) is None
    assert c.check(make_run(1, Usage(900, 100))) == Stop(
        StopReason.MAX_COST, "limit of 1000 tokens"
    )


def test_clock_not_read_without_max_seconds():
    def boom() -> datetime:
        raise AssertionError("clock read")

    assert TurnController(clock=boom).check(make_run(1)) is None


def test_clock_read_once_per_check():
    clock = FakeClock(START, timedelta(seconds=1))
    c = TurnController(max_seconds=100, clock=clock)
    c.check(make_run(1))
    assert clock() == START + timedelta(seconds=1)


def test_order_turns_then_time_then_tokens():
    clock = FakeClock(START + timedelta(seconds=100))
    c = TurnController(max_turns=1, max_seconds=10, max_tokens=5, clock=clock)
    run = make_run(1, Usage(10, 10))
    assert c.check(run).reason is StopReason.MAX_TURNS
    c = TurnController(max_turns=5, max_seconds=10, max_tokens=5, clock=clock)
    assert c.check(run).reason is StopReason.MAX_TIME
    c = TurnController(max_turns=5, max_seconds=1000, max_tokens=5, clock=clock)
    assert c.check(run).reason is StopReason.MAX_COST


def test_should_continue():
    c = TurnController(max_turns=2)
    assert c.should_continue(make_run(1)) is True
    assert c.should_continue(make_run(2)) is False


@pytest.mark.parametrize("kw", [{"max_turns": 0}, {"max_seconds": 0}, {"max_tokens": 0}])
def test_limits_below_one_rejected(kw):
    with pytest.raises(ValueError):
        TurnController(**kw)


def test_clock_attribute():
    clock = FakeClock(START)
    assert TurnController(clock=clock).clock is clock


def test_limit_sentence():
    s = limit_sentence(Stop(StopReason.MAX_TURNS, "limit of 8 turns"))
    assert s == "I stopped before finishing: the limit of 8 turns was reached."


def test_check_budget_ignores_the_turn_count():
    clock = FakeClock(START)
    c = TurnController(max_turns=1, max_seconds=30, max_tokens=100, clock=clock)
    assert c.check_budget(make_run(5)) is None
    clock.advance(30)
    assert c.check_budget(make_run(5)) == Stop(StopReason.MAX_TIME, "limit of 30 seconds")
    assert c.check_budget(make_run(5, Usage(60, 40))) == Stop(
        StopReason.MAX_TIME, "limit of 30 seconds"
    )
    c2 = TurnController(max_turns=1, max_tokens=100)
    assert c2.check_budget(make_run(5, Usage(60, 40))) == Stop(
        StopReason.MAX_COST, "limit of 100 tokens"
    )
