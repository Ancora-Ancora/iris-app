"""What each Run of a command may spend, and its record once it ends."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from iris.config import Settings
from iris.harness.budget import RunBudget
from iris.harness.database import DatabaseError
from iris.harness.problems import one_line
from iris.kept import Kept
from iris.runtime.telemetry import Telemetry
from iris.schemas.llm import Price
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

    def record(self, run: AgentRun, request: str, budget: RunBudget) -> str | None:
        """Keep the finished Run; the warning to show when it cannot be kept."""
        try:
            self.telemetry.record(run, request=request, model=self.model, cost=budget.snapshot().cost_used)
        except DatabaseError as error:
            return f"iris: this run is not recorded: {one_line(str(error))}"
        return None


def open_accounts(settings: Settings, kept: Kept) -> Accounts:
    return Accounts(
        kept.runs, settings.model, settings.budget_max_tokens, settings.budget_max_cost, settings.prices
    )
