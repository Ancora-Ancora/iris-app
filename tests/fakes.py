"""Test doubles."""

import threading
import time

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


class Answering:
    """A `spawn` for a LiveConversation: each job runs in a real thread, and `ask` returns when it
    ends, each Pending call answered with `approve` as soon as it is asked. Set `live` after."""

    def __init__(self, approve: bool = False, timeout: float = 5) -> None:
        self.approve = approve
        self.timeout = timeout
        self.live = None

    def __call__(self, job) -> None:
        thread = threading.Thread(target=job, daemon=True)
        thread.start()
        deadline = time.monotonic() + self.timeout
        while thread.is_alive():
            assert time.monotonic() < deadline, "the Run never ended"
            state = self.live.state()
            if state.pending is not None:
                self.live.decide(state.id, state.pending.number, approve=self.approve)
            thread.join(0.001)


class WordEmbeddings:
    """Vectors by the words of a text, the same at every run; `alike` makes two words mean the same."""

    def __init__(self, alike=None, fails=False):
        self.name = "words"
        self.asked = []
        self.fails = fails
        self._alike = alike or {}

    def _vector(self, text):
        import re
        import zlib

        vector = [0.0] * 512
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(self._alike.get(word, word).encode()) % 512] += 1
        return vector if any(vector) else [1.0, *vector[1:]]

    def embed_documents(self, texts):
        from iris.rag.embeddings import EmbeddingError

        if self.fails:
            raise EmbeddingError("the embeddings could not be had: down")
        self.asked.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]
