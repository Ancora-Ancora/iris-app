"""Live run of the Archive: a real model finds a detail inside an archived result.

Run with `python -m pytest -m live tests/live/test_live_context.py -s`. Written and collected,
not run on a host without credentials: outcomes go to docs/live-runs.md.
"""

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
from iris.mock_backend.store import Store
from iris.schemas.context import ContextPolicy
from iris.schemas.run import AgentRun, StopReason
from iris.schemas.tools import RiskLevel, ToolSpec
from iris.tools import build_registry
from tests.live.credentials import PROVIDERS, has_credentials

pytestmark = pytest.mark.live

DETAIL = "ZX-FAKE-0000"  # invented, not a real code
_LINES = 400
_DETAIL_LINE = 237

_REPORT_SPEC = ToolSpec(
    name="read_report",
    description="Returns the whole quarterly report.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskLevel.READ_ONLY,
)

REQUEST = (
    "What is the access code in the quarterly report? Read the report with read_report. "
    "If its result is archived, read the part that holds the code with read_archive."
)


@pytest.fixture(params=PROVIDERS)
def provider(request) -> str:
    name = request.param
    if not has_credentials(name, os.environ, PROJECT_ROOT / ".env", Path.home()):
        pytest.skip(f"no credentials for {name}")
    return name


def _report() -> str:
    lines = [f"line {n}: nothing to report for this entry." for n in range(_LINES)]
    lines[_DETAIL_LINE] = f"line {_DETAIL_LINE}: the access code is {DETAIL}."
    return "\n".join(lines)


def _ask(llm: LLMProvider, policy: ContextPolicy, identity: str) -> tuple[AgentRun, ContextManager]:
    """One Run with the registry and the manager on a single shared Archive."""
    archive = ContextArchive(policy.max_tool_result_tokens)
    registry = build_registry(Store(), archive)
    registry.register(_REPORT_SPEC, lambda: _report())
    context = ContextManager(identity, policy, archive)
    gate = ApprovalGate(registry, deny_all)
    return AgentLoop(llm, registry, gate, context).run(REQUEST), context


def test_detail_in_archived_result(provider):
    settings = load_settings(
        {}, {**os.environ, "IRIS_PROVIDER": provider}, PROJECT_ROOT / ".env"
    )
    # Only the budget comes from the settings: the report must stay above the default threshold.
    policy = ContextPolicy(max_tokens=settings.context_max_tokens)
    identity = load_system_prompt(str(settings.identity_path))
    run, context = _ask(create_provider(settings), policy, identity)
    # Estimate of each request beside the input tokens the Turn reported, to record.
    for turn, measure in zip(run.turns, context.measures.requests):
        print(f"request {turn.index}: estimate {measure.tokens}, reported {turn.usage.input_tokens}")
    called = [call.name for turn in run.turns for call in turn.proposed_calls]
    assert run.stop_reason is StopReason.COMPLETED, run.stop_detail
    assert "read_archive" in called, called
    assert DETAIL in (run.final_message or ""), run.final_message
