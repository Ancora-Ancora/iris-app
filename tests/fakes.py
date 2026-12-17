"""Test doubles."""

from iris.config import Settings
from iris.harness.gateway import LLMProvider
from iris.schemas.llm import LLMResponse, Usage


class FakeProvider(LLMProvider):
    def __init__(
        self,
        response: LLMResponse | None = None,
        error: Exception | None = None,
        responses: list[LLMResponse | Exception] | None = None,
    ):
        self.response = response or LLMResponse(
            content="Ciao", tool_calls=[], usage=Usage(12, 5), finish_reason="stop"
        )
        self.responses = responses
        self.error = error
        self.calls: list[list[dict[str, str]]] = []
        self.tools_seen: list = []
        self.settings: Settings | None = None

    def complete(self, messages, tools=None):
        self.calls.append([dict(m) for m in messages])
        self.tools_seen.append(tools)
        if self.error is not None:
            raise self.error
        if self.responses:
            index = min(len(self.calls), len(self.responses)) - 1
            item = self.responses[index]
            if isinstance(item, Exception):
                raise item
            return item
        return self.response
