"""What a command that pursues requests prints about a Run and its context, all to standard error."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from iris.config import Settings
from iris.effects import turn_line
from iris.harness.problems import one_line
from iris.rag.documents import Indexed
from iris.schemas.context import ContextMeasures
from iris.schemas.run import AgentRun, Turn

_TURN_LOGGER = "iris.harness.tool_turn"
_CONTEXT_LOGGER = "iris.harness.context_manager"


def print_turn(turn: Turn) -> None:
    print(turn_line(turn), file=sys.stderr)


def stop_line(run: AgentRun) -> str:
    line = f"stop: {run.stop_reason.value}"
    if run.stop_detail:
        line += f" ({one_line(run.stop_detail)})"
    return line


def measures_line(measures: ContextMeasures) -> str:
    summaries = measures.summaries
    return (
        f"[context: {len(measures.requests)} requests, peak about {measures.peak} tokens, "
        f"total about {measures.total}; {measures.compactions} compactions, "
        f"{measures.restarts} restarts, summaries "
        f"{summaries.input_tokens}+{summaries.output_tokens} tokens]"
    )


def documents_warning(indexed: Indexed) -> str | None:
    """Why the documents of the person are not searched, when they should be."""
    if indexed.problem is None:
        return None
    return f"iris: the documents are not searched: {one_line(str(indexed.problem))}"


def limits_warning(settings: Settings) -> str | None:
    """A warning when one Tool result may fill more than half of the Context, else None."""
    result, budget = settings.max_tool_result_tokens, settings.context_max_tokens
    if 2 * result <= budget:
        return None
    return (
        f"iris: warning: IRIS_MAX_TOOL_RESULT_TOKENS ({result}) is above half of "
        f"IRIS_CONTEXT_MAX_TOKENS ({budget}): one result may fill the context"
    )


@contextmanager
def context_log(verbose: bool) -> Iterator[None]:
    """Warnings of the context manager always, its info lines and the Turns' with `verbose`.

    One handler on standard error, so the default output has the same `[...]` form with or
    without a logging set-up of the process. Handlers and levels are restored on leaving.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(message)s]"))
    context = logging.getLogger(_CONTEXT_LOGGER)
    wanted = [(context, logging.INFO if verbose else logging.WARNING)]
    if verbose:
        wanted.append((logging.getLogger(_TURN_LOGGER), logging.INFO))
    saved = [(logger, logger.level, logger.propagate) for logger, _ in wanted]
    for logger, level in wanted:
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False  # a handler of the process would print the line a second time
    try:
        yield
    finally:
        for logger, level, propagate in saved:
            logger.removeHandler(handler)
            logger.setLevel(level)
            logger.propagate = propagate
