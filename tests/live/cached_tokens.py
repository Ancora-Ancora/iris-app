"""Reading the tokens a provider served from its cache, shared by the live tests and their unit test."""

from collections.abc import Callable
from typing import Any

NOT_REPORTED = "not reported"


def cached_tokens(usage: Any) -> int | None:
    """Cached input tokens of one SDK usage object (OpenAI or Anthropic shape), None when missing."""
    details = getattr(usage, "input_tokens_details", None)
    for value in (getattr(details, "cached_tokens", None), getattr(usage, "cache_read_input_tokens", None)):
        if isinstance(value, int):
            return value
    return None


class CachedTally:
    """Sums the cached tokens of every response an SDK `create` method returns."""

    def __init__(self) -> None:
        self.total: int | None = None  # None until a response reports

    def wrap(self, create: Callable[..., Any]) -> Callable[..., Any]:
        def counted(*args: Any, **kwargs: Any) -> Any:
            response = create(*args, **kwargs)
            cached = cached_tokens(getattr(response, "usage", None))
            if cached is not None:
                self.total = (self.total or 0) + cached
            return response

        return counted

    def text(self) -> str:
        return NOT_REPORTED if self.total is None else str(self.total)
