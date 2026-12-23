"""Live run of a long Conversation: a real model holds the 30 exchanges of the sample with a tight budget.

Run with `python -m pytest -m live tests/live/test_live_long_context.py -s`. Written and collected,
not run on a host without credentials: outcomes go to docs/live-runs.md.
"""

import dataclasses
import os
from pathlib import Path

import pytest

from iris.config import PROJECT_ROOT, load_settings
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider, create_provider
from iris.harness.loop import AgentLoop
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.sample import EXCHANGES, FACTS, SAMPLE_POLICIES
from iris.harness.tokens import message_tokens
from iris.mock_backend.store import Store
from iris.schemas.context import Message
from iris.schemas.llm import LLMResponse
from iris.schemas.run import StopReason
from iris.tools import build_registry
from tests.live.cached_tokens import CachedTally
from tests.live.credentials import PROVIDERS, has_credentials

pytestmark = pytest.mark.live

# The demo's 2500 is too tight with the real identity (SOUL.md and the Tool declarations take about
# 1,490 estimated tokens): it would compact about 20 times or restart in a loop.
POLICY = dataclasses.replace(dict(SAMPLE_POLICIES)["on"], max_tokens=4000)
BUDGET = POLICY.max_tokens


@pytest.fixture(params=PROVIDERS)
def provider(request) -> str:
    name = request.param
    if not has_credentials(name, os.environ, PROJECT_ROOT / ".env", Path.home()):
        pytest.skip(f"no credentials for {name}")
    return name


def _tokens(request: list[dict]) -> int:
    return sum(message_tokens(Message(m["role"], str(m["content"]))) for m in request)


class _Recording(LLMProvider):
    """Passes each request to the real provider and keeps the last one as it was sent."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner = inner
        self.last: list[dict] = []

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        self.last = list(messages)
        return self.inner.complete(messages, tools)


def test_long_conversation_with_a_tight_budget(provider):
    settings = load_settings({}, {**os.environ, "IRIS_PROVIDER": provider}, PROJECT_ROOT / ".env")
    real = create_provider(settings)
    llm = _Recording(real)
    identity = load_system_prompt(str(settings.identity_path))

    # Cached tokens: the SDK client's method is wrapped here, the provider is left as it is.
    cached = CachedTally()
    resource = real._client.responses if provider == "openai" else real._client.messages
    resource.create = cached.wrap(resource.create)

    summary_requests: list[list[dict]] = []
    summaries: list[str] = []

    def complete(messages: list[dict]) -> LLMResponse:
        summary_requests.append(messages)
        response = real.complete(messages)
        summaries.append(response.content)
        return response

    archive = ContextArchive(POLICY.max_tool_result_tokens)
    registry = build_registry(Store(), archive)
    context = ContextManager(identity, POLICY, archive, complete=complete, risk=registry.risk)
    loop = AgentLoop(llm, registry, ApprovalGate(registry, deny_all), context)

    final = ""
    try:
        for number, exchange in enumerate(EXCHANGES, start=1):
            run = loop.run(exchange.request)
            context.keep(run, protected=exchange.protected)
            assert run.stop_reason is StopReason.COMPLETED, f"exchange {number}: {run.stop_detail}"
            final = run.final_message or ""
    finally:
        # Printed also when an exchange fails or raises: a failed live run is recorded.
        measures = context.measures
        kept = [fact for fact in FACTS if fact in final]
        print(f"\n{provider}: peak {measures.peak}, total {measures.total} (budget {BUDGET})")
        print(f"compactions {measures.compactions}, restarts {measures.restarts}")
        for number, text in enumerate(summaries, start=1):
            print(f"summary {number}: {text}")
        print(f"facts kept: {len(kept)} of {len(FACTS)} {kept}")
        print(f"cached tokens: {cached.text()}")

    assert measures.compactions >= 1
    assert all(m.tokens <= BUDGET for m in measures.requests)
    assert summary_requests
    assert all(_tokens(r) <= BUDGET for r in summary_requests)
    # The marked instruction is in the last request of the Conversation.
    assert any(EXCHANGES[0].request in str(m["content"]) for m in llm.last), llm.last
