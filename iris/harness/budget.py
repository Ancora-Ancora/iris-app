"""What a Run may spend, in tokens and in money, counted for everyone who spends for it."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from iris.harness.gateway import LLMProvider
from iris.schemas.llm import LLMResponse, Price, Usage

_MILLION = Decimal(1_000_000)
_TOKENS, _MONEY = "spending limit of ", "spending limit of $"


def is_spending_limit(detail: str | None) -> bool:
    """Whether a Run stopped with this detail because of its `RunBudget`."""
    return (detail or "").startswith(_TOKENS)


class BudgetExhausted(Exception):
    """The budget is used up: the text says which limit was reached."""


@dataclass(frozen=True)
class BudgetSnapshot:
    tokens_used: int
    cost_used: Decimal | None  # None when a model without a price was used
    exhausted: Literal["tokens", "cost"] | None


class RunBudget:
    """Once used up it stays so; it may be shared, also between threads. No limit by default."""

    def __init__(
        self,
        max_tokens: int | None = None,
        max_cost: Decimal | None = None,
        prices: Mapping[str, Price] | None = None,
    ) -> None:
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if max_cost is not None and not (max_cost.is_finite() and max_cost > 0):
            raise ValueError("max_cost must be above 0")
        self._max_tokens = max_tokens
        self._max_cost = max_cost
        self._prices = dict(prices or {})
        self._lock = threading.Lock()
        self._tokens = 0
        self._cost: Decimal | None = Decimal(0)
        self._exhausted: Literal["tokens", "cost"] | None = None
        self._reason: str | None = None

    def charge(self, usage: Usage, model: str) -> None:
        """Count one request to the model; `BudgetExhausted`, counting nothing, when already used up."""
        self.spend(usage, model, Decimal(0))

    def spend(self, usage: Usage, model: str, fee: Decimal) -> None:
        """As `charge`, with a fee in dollars beside the tokens; `BudgetExhausted`, counting nothing, when already used up."""
        with self._lock:
            if self._reason is not None:
                raise BudgetExhausted(self._reason)
            self._tokens += usage.input_tokens + usage.output_tokens
            price = self._prices.get(model)
            if price is None:
                self._miss(model)
            elif self._cost is not None:
                spent = usage.input_tokens * price.input + usage.output_tokens * price.output
                self._cost += spent / _MILLION + fee
            if self._reason is not None:
                return
            if self._max_tokens is not None and self._tokens >= self._max_tokens:
                self._exhaust("tokens", f"{_TOKENS}{self._max_tokens} tokens")
            elif self._max_cost is not None and self._cost is not None and self._cost >= self._max_cost:
                self._exhaust("cost", f"{_MONEY}{self._max_cost}")

    def refusal(self, model: str) -> str | None:
        """Why no request to the model may be sent, or None.

        With a limit in money a model without a price uses the budget up.
        """
        with self._lock:
            if self._reason is None and self._max_cost is not None and model not in self._prices:
                self._miss(model)
            return self._reason

    def require(self, model: str) -> None:
        """`BudgetExhausted` when no request to the model may be sent."""
        if (reason := self.refusal(model)) is not None:
            raise BudgetExhausted(reason)

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return BudgetSnapshot(self._tokens, self._cost, self._exhausted)

    def _miss(self, model: str) -> None:
        self._cost = None
        if self._max_cost is not None:
            self._exhaust(
                "cost", f"{_MONEY}{self._max_cost} (the model {model} has no price in IRIS_PRICES)"
            )

    def _exhaust(self, which: Literal["tokens", "cost"], reason: str) -> None:
        self._exhausted, self._reason = which, reason


class Meter(LLMProvider):
    """A Provider that charges each request to `budget`, the one of the Run in progress.

    For who asks the model on behalf of a Run outside its loop, which charges its own requests.
    """

    def __init__(self, provider: LLMProvider, model: str) -> None:
        self._provider = provider
        self._model = model
        self.budget = RunBudget()

    def complete(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> LLMResponse:
        budget = self.budget
        budget.require(self._model)
        response = self._provider.complete(messages, tools)
        budget.charge(response.usage, self._model)
        return response
