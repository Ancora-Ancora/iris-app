import re

from iris.harness.context_archive import ContextArchive
from iris.harness.sample import (
    EXCHANGES,
    FACTS,
    SAMPLE_POLICIES,
    SYSTEM,
    run_sample,
    simulated_summary,
)
from iris.harness.tokens import estimate, message_tokens, tools_tokens
from iris.harness.tool_turn import offered
from iris.mock_backend.store import Store
from iris.schemas.context import Message
from iris.tools import build_registry

POLICIES = dict(SAMPLE_POLICIES)
BUDGET = POLICIES["on"].max_tokens


def tokens(messages):
    return sum(message_tokens(Message(m["role"], m["content"])) for m in messages)


def held(request, text):
    return any(text in m["content"] for m in request)


def test_sample_has_thirty_exchanges_starting_with_a_protected_instruction():
    assert len(EXCHANGES) == 30
    assert EXCHANGES[0].protected
    assert not any(e.protected for e in EXCHANGES[1:])
    assert "Fact: " not in EXCHANGES[-1].request
    assert not any(fact in EXCHANGES[-1].request for fact in FACTS)


def test_policies_are_off_on_and_aggressive():
    assert [name for name, _ in SAMPLE_POLICIES] == ["off", "on", "on, aggressive"]
    assert POLICIES["off"].compact_threshold == 1


def test_on_compacts_within_the_budget_without_restarting():  # AC1
    result = run_sample(POLICIES["on"])
    assert result.measures.compactions >= 2
    assert result.measures.restarts == 0
    assert len(result.requests) == len(EXCHANGES) == len(result.measures.requests)
    assert all(m.tokens <= BUDGET for m in result.measures.requests)
    assert result.summary_requests
    assert all(tokens(r) <= BUDGET for r in result.summary_requests)


def test_on_keeps_the_instruction_and_the_three_facts():  # AC2
    result = run_sample(POLICIES["on"])
    last = result.requests[-1]
    assert held(last, EXCHANGES[0].request)
    assert all(held(last, fact) for fact in FACTS)
    assert result.kept == 3
    assert all(fact in result.answer for fact in FACTS)


def test_off_holds_everything_and_never_summarises():
    result = run_sample(POLICIES["off"])
    assert result.measures.compactions == 0 and result.summary_requests == []
    assert result.kept == 3


def test_on_costs_less_than_off():  # AC4
    off, on = run_sample(POLICIES["off"]).measures, run_sample(POLICIES["on"]).measures
    assert sum(m.tokens for m in on.requests) < sum(m.tokens for m in off.requests)
    assert max(m.tokens for m in on.requests) < max(m.tokens for m in off.requests)
    assert on.summaries.input_tokens > 0 and on.summaries.output_tokens > 0
    assert off.summaries.input_tokens == 0


def test_prefix_reused_after_each_compaction_is_only_tools_and_head():  # AC4
    result = run_sample(POLICIES["on"])
    measures = result.measures.requests
    assert result.requests[0][0] == {"role": "system", "content": SYSTEM}
    base = tools_tokens(offered(build_registry(Store(), ContextArchive()))) + message_tokens(
        Message("system", SYSTEM)
    )
    assert measures[0].reused == 0
    compacted = 0
    for before, now in zip(measures, measures[1:]):
        if now.reused == before.tokens:
            continue
        assert now.reused == base
        compacted += 1
    assert compacted == result.measures.compactions


def test_aggressive_loses_a_fact_found_in_the_archive():  # AC4
    result = run_sample(POLICIES["on, aggressive"])
    assert result.kept < 3
    lost = [fact for fact in FACTS if fact not in result.answer]
    assert lost
    first = lost[0]
    assert not held(result.requests[-1], first)
    refs = {ref for m in result.requests[-1] for ref in re.findall(r"arc-\d+", m["content"])}
    assert any(first in result.archive.read(ref) for ref in refs)


def test_two_runs_give_equal_measures():
    for _, policy in SAMPLE_POLICIES:
        assert run_sample(policy).measures == run_sample(policy).measures


def test_simulated_summary_copies_marked_sentences_newest_first_within_its_limit():
    messages = [
        {"role": "user", "content": "Current date and time: x\n\nHello. Fact: the first thing. More."},
        {"role": "user", "content": "Fact: the second thing."},
    ]
    response = simulated_summary(messages)
    assert response.finish_reason == "stop" and not response.tool_calls
    assert response.content.index("second") < response.content.index("first")
    assert simulated_summary(messages) == response


def test_simulated_summary_reports_the_estimated_usage():
    messages = [{"role": "user", "content": "Fact: the sky is grey."}]
    reply = simulated_summary(messages)
    assert reply.usage.input_tokens == message_tokens(Message("user", messages[0]["content"]))
    assert reply.usage.output_tokens == estimate(reply.content) > 0
