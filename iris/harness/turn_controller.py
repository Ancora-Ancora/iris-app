"""The limits of a Run: turns, wall-clock time and tokens."""

from collections.abc import Callable
from datetime import datetime
from typing import NamedTuple

from iris.harness.now import local_now
from iris.schemas.run import AgentRun, StopReason


class Stop(NamedTuple):
    reason: StopReason
    detail: str


class TurnController:
    def __init__(
        self,
        max_turns: int = 8,
        max_seconds: int | None = None,
        max_tokens: int | None = None,
        clock: Callable[[], datetime] = local_now,
    ) -> None:
        for name, value in (
            ("max_turns", max_turns),
            ("max_seconds", max_seconds),
            ("max_tokens", max_tokens),
        ):
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        self.max_turns = max_turns
        self.max_seconds = max_seconds
        self.max_tokens = max_tokens
        self.clock = clock

    def check(self, run: AgentRun) -> Stop | None:
        """The limit the Run has reached, checked in order turns, time, tokens."""
        if len(run.turns) >= self.max_turns:
            return Stop(StopReason.MAX_TURNS, f"limit of {self.max_turns} turns")
        return self.check_budget(run)

    def check_budget(self, run: AgentRun) -> Stop | None:
        """The time or token limit the Run has reached, ignoring the turn count."""
        if self.max_seconds is not None:
            elapsed = (self.clock() - run.started_at).total_seconds()
            if elapsed >= self.max_seconds:
                return Stop(StopReason.MAX_TIME, f"limit of {self.max_seconds} seconds")
        if self.max_tokens is not None:
            used = run.usage.input_tokens + run.usage.output_tokens
            if used >= self.max_tokens:
                return Stop(StopReason.MAX_COST, f"limit of {self.max_tokens} tokens")
        return None

    def should_continue(self, run: AgentRun) -> bool:
        return self.check(run) is None


def limit_sentence(stop: Stop) -> str:
    return f"I stopped before finishing: the {stop.detail} was reached."
