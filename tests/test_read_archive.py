import json

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness.context_archive import ContextArchive
from iris.mock_backend.store import Store
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools import build_registry

FIVE = ["recall", "search_web", "save_note", "set_reminder", "send_message"]


def call(**arguments):
    return ToolCall("c1", "read_archive", json.dumps(arguments))


@pytest.fixture
def archive():
    archive = ContextArchive()
    archive.save("\n".join(f"line {i}" for i in range(50)), "tool_result")
    return archive


@pytest.fixture
def registry(archive):
    return build_registry(Store(), archive)


def test_registered_last_only_with_an_archive(registry):
    assert [s.name for s in registry.specs()] == FIVE + ["read_archive"]
    assert [s.name for s in build_registry(Store()).specs()] == FIVE


def test_read_only_and_needs_no_approval(registry):
    assert registry.risk("read_archive") is RiskLevel.READ_ONLY
    assert ApprovalGate(registry).requires_approval(call(ref="arc-1")) is False


def test_reads_lines(registry):
    result = registry.execute(call(ref="arc-1", offset=35, limit=5))
    assert result.error is None
    assert result.content == "\n".join(f"line {i}" for i in range(35, 40))


def test_defaults_and_integral_float(registry):
    assert registry.execute(call(ref="arc-1")).content.startswith("line 0\nline 1")
    result = registry.execute(call(ref="arc-1", offset=3.0, limit=1))
    assert result.content == "line 3"


def test_unknown_reference(registry):
    result = registry.execute(call(ref="arc-9"))
    assert result.error == "unknown archive reference arc-9"


def test_offset_past_the_end(registry):
    result = registry.execute(call(ref="arc-1", offset=50))
    assert "50 lines" in result.error


@pytest.mark.parametrize(
    "arguments",
    [{"ref": "arc-1", "offset": -1}, {"ref": "arc-1", "limit": 0}, {}, {"ref": "arc-1", "x": 1}],
)
def test_schema_refuses(registry, arguments):
    result = registry.execute(call(**arguments))
    assert result.error and not result.content
