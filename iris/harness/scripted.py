"""Scripted model and fake clock for `demo_ciclo` and tests; not used by the rest of the package."""

from __future__ import annotations

import copy
import itertools
import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from iris.harness.gateway import LLMProvider, ProviderError
from iris.schemas.llm import LLMResponse, ToolCall, Usage

_call_ids = itertools.count(1)


def answer(text: str, usage: Usage = Usage(10, 5)) -> LLMResponse:
    return LLMResponse(content=text, tool_calls=[], usage=usage, finish_reason="stop")


def calls(
    *pairs: tuple[str, dict],
    usage: Usage = Usage(10, 5),
    finish_reason: str = "tool_calls",
) -> LLMResponse:
    tool_calls = [
        ToolCall(id=f"call_{next(_call_ids)}", name=name, arguments=json.dumps(args))
        for name, args in pairs
    ]
    return LLMResponse(content="", tool_calls=tool_calls, usage=usage, finish_reason=finish_reason)


class ScriptedProvider(LLMProvider):
    def __init__(self, steps: Sequence[LLMResponse | ProviderError]) -> None:
        self._steps = list(steps)
        self._next = 0
        self.requests: list[tuple[list[dict[str, Any]], list[dict] | None]] = []

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> LLMResponse:
        self.requests.append((copy.deepcopy(messages), tools))
        step = self._steps[min(self._next, len(self._steps) - 1)]
        self._next += 1
        if isinstance(step, ProviderError):
            raise step
        return step


class FakeClock:
    def __init__(self, start: datetime, step: timedelta = timedelta(0)) -> None:
        self._now = start
        self._step = step

    def __call__(self) -> datetime:
        now = self._now
        self._now = now + self._step
        return now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
