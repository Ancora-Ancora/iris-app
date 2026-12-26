"""What each Run of a command may spend, and its record once it ends."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from iris.config import Settings
from iris.harness.budget import Meter, RunBudget
from iris.harness.database import DatabaseError
from iris.harness.loop import AgentLoop
from iris.harness.problems import one_line
from iris.kept import Kept
from iris.runtime.telemetry import Telemetry
from iris.schemas.llm import Price
from iris.schemas.media import Content, text_of
from iris.schemas.run import AgentRun


@dataclass(frozen=True)
class Accounts:
    telemetry: Telemetry
    model: str
    max_tokens: int | None = None
    max_cost: Decimal | None = None
    prices: Mapping[str, Price] = field(default_factory=dict)

    def budget(self) -> RunBudget:
        """A new one, for one Run and whoever spends for it."""
        return RunBudget(self.max_tokens, self.max_cost, self.prices)

    def pursue(self, loop: AgentLoop, meter: Meter, content: Content) -> AgentRun:
        """One Run of a command at the terminal: its own budget, its record, the warning on stderr."""
        loop.budget = meter.budget = budget = self.budget()
        run = loop.run(content)
        warning = self.record(run, text_of(content), budget)
        if warning:
            print(warning, file=sys.stderr)
        return run

    def record(self, run: AgentRun, request: str, budget: RunBudget) -> str | None:
        """Keep the finished Run; the warning to show when it cannot be kept."""
        try:
            self.telemetry.record(run, request=request, model=self.model, cost=budget.snapshot().cost_used)
        except Exception as error:  # whatever it is, the answer is still given
            why = str(error) if isinstance(error, DatabaseError) else type(error).__name__
            return f"iris: this run is not recorded: {one_line(why)}"
        return None


def new_budget(settings: Settings) -> RunBudget:
    """With the limits and the prices of the configuration."""
    return RunBudget(settings.budget_max_tokens, settings.budget_max_cost, settings.prices)


def open_accounts(settings: Settings, kept: Kept) -> Accounts:
    return Accounts(
        kept.runs, settings.model, settings.budget_max_tokens, settings.budget_max_cost, settings.prices
    )
