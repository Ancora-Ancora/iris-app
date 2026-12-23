"""What a Run may spend: exact sums, a budget used up for good, models without a price."""

from decimal import Decimal

import pytest

from iris.config import ConfigError, load_settings
from iris.harness.budget import BudgetExhausted, BudgetSnapshot, Meter, Price, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.gateway import ProviderError
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.gates.approval import ApprovalGate, deny_all
from iris.mock_backend.store import Store
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import StopReason
from iris.tools import build_registry

PRICES = {"m": Price(Decimal("0.10"), Decimal("0.40"))}
SPENT = Usage(1000, 100)  # 0.00014
SEARCH = ("search_web", {"query": "x"})
MESSAGE = ("send_message", {"to": "Marta Rossi", "text": "x"})


def spending(response, usage=SPENT):
    return LLMResponse(response.content, response.tool_calls, usage, response.finish_reason)


def loop(provider, budget, model="m", policy=ContextPolicy(), meter=None):
    archive = ContextArchive()
    registry = build_registry(Store(), archive)
    context = ContextManager("ID", policy, archive, complete=meter and meter.complete, risk=registry.risk)
    return AgentLoop(provider, registry, ApprovalGate(registry, deny_all), context, budget=budget, model=model), context


def test_exact_sum():
    budget = RunBudget(prices=PRICES)
    budget.charge(SPENT, "m"), budget.charge(SPENT, "m")
    assert budget.snapshot() == BudgetSnapshot(2200, Decimal("0.00028"), None) and budget.refusal("m") is None


def test_nothing_spent():
    assert RunBudget().snapshot() == BudgetSnapshot(0, Decimal(0), None)


@pytest.mark.parametrize("limits,which", [
    ({"max_tokens": 1100}, "tokens"), ({"max_cost": Decimal("0.00014")}, "cost"),
    ({"max_tokens": 5000, "max_cost": Decimal("0.0001")}, "cost"),
])  # fmt: skip
def test_used_up_for_good(limits, which):
    budget = RunBudget(prices=PRICES, **limits)
    budget.charge(SPENT, "m")
    before = budget.snapshot()
    assert before.exhausted == which and budget.refusal("m")
    for usage in (SPENT, Usage(0, 0)):
        with pytest.raises(BudgetExhausted):
            budget.charge(usage, "m")
    assert budget.snapshot() == before


def test_one_token_below_the_limit_goes_on():
    budget = RunBudget(max_tokens=1101)
    budget.charge(SPENT, "m")
    assert budget.refusal("m") is None and budget.snapshot().exhausted is None


def test_cost_unknown_without_a_price():
    budget = RunBudget(prices=PRICES)
    budget.charge(SPENT, "m"), budget.charge(SPENT, "x"), budget.charge(SPENT, "m")
    assert budget.snapshot() == BudgetSnapshot(3300, None, None)


def test_limit_in_money_without_a_price():
    provider = ScriptedProvider([answer("Ciao.")])
    budget = RunBudget(max_cost=Decimal(1), prices=PRICES)
    run = loop(provider, budget, "senza-prezzo")[0].run("Ciao")
    assert run.stop_reason is StopReason.MAX_COST and provider.requests == []
    assert "senza-prezzo" in run.stop_detail and "IRIS_PRICES" in run.stop_detail
    assert budget.snapshot().exhausted == "cost" and budget.snapshot().cost_used is None
    with pytest.raises(BudgetExhausted):
        budget.charge(SPENT, "m")


def test_charge_without_a_price_with_a_limit_in_money():
    budget = RunBudget(max_cost=Decimal(1), prices=PRICES)
    budget.charge(SPENT, "x")
    assert budget.snapshot() == BudgetSnapshot(1100, None, "cost")


@pytest.mark.parametrize("limits", [{"max_tokens": 0}, {"max_cost": Decimal(0)}, {"max_cost": Decimal("NaN")}])
def test_limits_above_zero(limits):
    with pytest.raises(ValueError):
        RunBudget(**limits)


def test_loop_stops_at_the_limit_in_money():
    provider = ScriptedProvider([spending(calls(SEARCH))])
    budget = RunBudget(max_cost=Decimal("0.0002"), prices=PRICES)
    run = loop(provider, budget)[0].run("Cerca")
    assert run.stop_reason is StopReason.MAX_COST and len(run.turns) == 2 == len(provider.requests)
    assert budget.snapshot() == BudgetSnapshot(2200, Decimal("0.00028"), "cost")
    assert "$0.0002" in run.stop_detail and "$0.0002" in run.final_message


def test_answer_that_uses_up_the_budget_is_given():
    run = loop(ScriptedProvider([spending(answer("Ciao."))]), RunBudget(max_tokens=1))[0].run("Ciao")
    assert run.stop_reason is StopReason.COMPLETED and run.final_message == "Ciao."


def test_budget_used_up_by_another():
    budget = RunBudget(max_tokens=10)
    budget.charge(SPENT, "m")
    provider = ScriptedProvider([answer("Ciao.")])
    run = loop(provider, budget)[0].run("Ciao")
    assert run.stop_reason is StopReason.MAX_COST and provider.requests == [] and run.turns == []


def test_used_up_by_another_during_the_request():
    budget = RunBudget(max_tokens=10)

    class Slow(ScriptedProvider):
        def complete(self, messages, tools=None):
            budget.charge(SPENT, "m")
            return super().complete(messages, tools)

    run = loop(Slow([spending(calls(SEARCH))]), budget)[0].run("Cerca")
    assert run.stop_reason is StopReason.MAX_COST and budget.snapshot().tokens_used == 1100
    assert not any(turn.results for turn in run.turns)


def test_no_last_request_after_a_denial():
    provider = ScriptedProvider([spending(calls(MESSAGE)), answer("x")])
    run = loop(provider, RunBudget(max_tokens=100))[0].run("Scrivi")
    assert run.stop_reason is StopReason.DENIED and len(provider.requests) == 1


def test_a_failed_request_costs_nothing():
    budget = RunBudget(prices=PRICES)
    loop(ScriptedProvider([ProviderError("x")]), budget)[0].run("Ciao")
    assert budget.snapshot().tokens_used == 0


def test_summaries_are_charged():
    policy = ContextPolicy(compact_threshold=0, keep_recent=0)
    provider = ScriptedProvider([spending(answer("blah " * 90))])
    meter = Meter(ScriptedProvider([spending(answer("Breve."))]), "m")
    pursue, context = loop(provider, None, policy=policy, meter=meter)
    for request, requests in (("Uno " * 40, 1), ("Due", 2)):
        pursue.budget = meter.budget = RunBudget(prices=PRICES)
        context.keep(pursue.run(request))
    assert context.measures.compactions == 1
    assert meter.budget.snapshot() == BudgetSnapshot(2200, Decimal("0.00028"), None)


def test_meter_refuses_when_used_up():
    provider = ScriptedProvider([answer("x")])
    meter = Meter(provider, "m")
    meter.budget = RunBudget(max_tokens=1)
    meter.budget.charge(SPENT, "m")
    with pytest.raises(BudgetExhausted):
        meter.complete([])
    assert provider.requests == []


def settings(**env):
    return load_settings(environ=env, env_file=None)


def test_settings():
    read = settings(IRIS_PRICES="gpt-6-luna=0.10/0.40, altro=1/2", IRIS_BUDGET_MAX_COST="0.05", IRIS_BUDGET_MAX_TOKENS="900")
    assert read.prices == {"gpt-6-luna": PRICES["m"], "altro": Price(Decimal(1), Decimal(2))}
    assert (read.budget_max_cost, read.budget_max_tokens) == (Decimal("0.05"), 900)
    assert (settings().prices, settings().budget_max_cost, settings().budget_max_tokens) == ({}, None, None)


@pytest.mark.parametrize("name,value", [
    ("IRIS_PRICES", "gpt-6-luna=poco"), ("IRIS_PRICES", "gpt-6-luna"), ("IRIS_PRICES", "=1/2"), ("IRIS_PRICES", "a=1/-2"),
    ("IRIS_PRICES", "a=1/2,a=1/3"), ("IRIS_BUDGET_MAX_COST", "0"), ("IRIS_BUDGET_MAX_COST", "-1"),
    ("IRIS_BUDGET_MAX_COST", "NaN"), ("IRIS_BUDGET_MAX_COST", "1,5"), ("IRIS_BUDGET_MAX_TOKENS", "0"),
])  # fmt: skip
def test_settings_that_cannot_be_read(name, value):
    with pytest.raises(ConfigError, match=name):
        settings(**{name: value})
