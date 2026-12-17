"""Live tests against the real model. Run with `python -m pytest -m live`."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from iris.config import PROJECT_ROOT, load_settings
from iris.harness.gateway import LLMProvider, create_provider
from iris.harness.output_parser import parse_with_retry
from iris.harness.prompt_loader import load_system_prompt
from iris.schemas.domain import AgentResponse
from iris.schemas.llm import LLMResponse, Usage
from iris.structured_hello import _now, build_messages
from tests.live.credentials import PROVIDERS, has_credentials

pytestmark = pytest.mark.live


@pytest.fixture(params=PROVIDERS)
def provider(request) -> str:
    name = request.param
    if not has_credentials(name, os.environ, PROJECT_ROOT / ".env", Path.home()):
        pytest.skip(f"no credentials for {name}")
    return name


QUESTION = "Chi sei?"


def _run(provider: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "iris.llm_hello", *args, QUESTION],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "IRIS_PROVIDER": provider},
    )


def _output(*results: subprocess.CompletedProcess) -> str:
    return "\n".join(f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}" for r in results)


def test_ac1_answer(provider):
    result = _run(provider, "--verbose")
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    assert result.stdout.strip(), _output(result)


def test_ac5_markers(provider):
    first = _run(provider, "--identity", "tests/fixtures/identity_a.md")
    second = _run(provider, "--identity", "tests/fixtures/identity_b.md")
    assert first.returncode == 0 and second.returncode == 0, _output(first, second)
    assert "PERSONALE" in first.stdout, _output(first)
    assert "UFFICIO" in second.stdout, _output(second)


def test_structured_answer(provider):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "iris.structured_hello",
            "--verbose",
            "Ricordami di chiamare Marta domani alle 10",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "IRIS_PROVIDER": provider},
    )
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    AgentResponse.model_validate_json(result.stdout)


class _FirstAnswerForced(LLMProvider):
    """Returns a fixed, non-conforming first answer; later calls go to the real provider."""

    def __init__(self, real: LLMProvider):
        self.real = real
        self.real_responses: list[LLMResponse] = []
        self.calls = 0

    def complete(self, messages, tools=None):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse('{"message": "Va bene"}', [], Usage(0, 0), "stop")
        response = self.real.complete(messages, tools)
        self.real_responses.append(response)
        return response


def test_forced_correction(provider):
    settings = load_settings(
        environ={**os.environ, "IRIS_PROVIDER": provider},
        env_file=PROJECT_ROOT / ".env",
    )
    wrapper = _FirstAnswerForced(create_provider(settings))
    identity = load_system_prompt(str(settings.identity_path))
    messages = build_messages(identity, "Ricordami di chiamare Marta domani alle 10", _now())
    try:
        answer = parse_with_retry(wrapper, messages, AgentResponse, max_attempts=2)
    finally:
        for response in wrapper.real_responses:
            print(
                f"model={settings.model} tokens in={response.usage.input_tokens} "
                f"out={response.usage.output_tokens} finish={response.finish_reason}"
            )
    assert isinstance(answer, AgentResponse)
    assert len(wrapper.real_responses) == 1


def _run_tools(provider: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "iris.tools_hello", "--verbose", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "IRIS_PROVIDER": provider},
    )


def test_tool_asked_for(provider):
    result = _run_tools(provider, "Ricordami di chiamare Marta il 20 gennaio 2027 alle 10")
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    assert "set_reminder done" in result.stderr, _output(result)
    assert "reminder reminder-4" in result.stderr, _output(result)


def test_denied_message(provider):
    result = _run_tools(provider, "--nega", "Scrivi a Marta Rossi che arrivo alle 8")
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    assert "send_message denied" in result.stderr, _output(result)
    assert "[no effects]" in result.stderr, _output(result)
    assert result.stdout.strip(), _output(result)
