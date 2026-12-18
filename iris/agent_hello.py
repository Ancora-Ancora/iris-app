"""Entry point: one request, one Run of the agent loop on a new Mock store."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from iris.config import ConfigError, load_settings
from iris.effects import print_effects, turn_line
from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.loop import AgentLoop
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.problems import one_line
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.context import ContextPolicy, measures_as_dict
from iris.schemas.run import StopReason, Turn, run_as_dict
from iris.schemas.text import visible_only
from iris.tools import build_registry

_TURN_LOGGER = "iris.harness.tool_turn"
_CONTEXT_LOGGER = "iris.harness.context_manager"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.agent_hello",
        description="Ask IRIS to pursue a request over several Turns (simulated, not kept).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print provider, model, identity, each call and the run id to stderr",
    )
    parser.add_argument("--model", help="model name (overrides IRIS_MODEL)")
    parser.add_argument("--identity", help="identity file (overrides IRIS_IDENTITY)")
    parser.add_argument(
        "--nega", action="store_true", help="deny every critical call without asking"
    )
    parser.add_argument("--max-turns", help="most Turns of the Run (overrides IRIS_MAX_TURNS)")
    parser.add_argument(
        "--max-seconds", help="most seconds of the Run (overrides IRIS_MAX_SECONDS)"
    )
    parser.add_argument("--max-tokens", help="most tokens of the Run (overrides IRIS_MAX_TOKENS)")
    parser.add_argument(
        "--trace", action="store_true", help="print the whole Run as JSON to stderr"
    )
    parser.add_argument("request", nargs="+", help="the request")
    return parser.parse_args(argv)


def _print_turn(turn: Turn) -> None:
    print(turn_line(turn), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    request = " ".join(args.request)
    loggers = [logging.getLogger(_TURN_LOGGER), logging.getLogger(_CONTEXT_LOGGER)]
    try:
        settings = load_settings(
            {
                "model": args.model,
                "identity": args.identity,
                "max_turns": args.max_turns,
                "max_seconds": args.max_seconds,
                "max_tokens": args.max_tokens,
            }
        )
        provider = create_provider(settings)
        identity = load_system_prompt(str(settings.identity_path))
        store = Store()
        archive = ContextArchive(settings.max_tool_result_tokens)
        registry = build_registry(store, archive)
        gate = ApprovalGate(registry, deny_all if args.nega else ask_on_terminal)
        policy = ContextPolicy(
            max_tokens=settings.context_max_tokens,
            max_tool_result_tokens=settings.max_tool_result_tokens,
        )
        context = ContextManager(identity, policy, archive)
        controller = TurnController(settings.max_turns, settings.max_seconds, settings.max_tokens)
    except (ConfigError, FileNotFoundError, ValueError, ProviderError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    loop = AgentLoop(provider, registry, gate, context, controller=controller, on_turn=_print_turn)
    if args.verbose:
        print(
            f"[provider={settings.provider} model={settings.model} "
            f"identity={settings.identity_label}]",
            file=sys.stderr,
        )
    handler = None
    saved_levels = [logger.level for logger in loggers]
    if args.verbose:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(message)s]"))
        for logger in loggers:
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
    before = store.snapshot()
    try:
        try:
            run = loop.run(request)
        except ConfigError as error:  # e.g. no Claude sign-in, known only at the first request
            print(f"iris: {one_line(str(error))}", file=sys.stderr)
            return 1
        finally:
            for logger, level in zip(loggers, saved_levels):
                if handler is not None:
                    logger.removeHandler(handler)
                logger.setLevel(level)
        stop = f"stop: {run.stop_reason.value}"
        if run.stop_detail:
            stop += f" ({one_line(run.stop_detail)})"
        print(stop, file=sys.stderr)
        if args.verbose:
            measures = context.measures
            print(
                f"[context: {len(measures.requests)} requests, peak about {measures.peak} tokens, "
                f"total about {measures.total}]",
                file=sys.stderr,
            )
            print(f"[run_id={run.run_id}]", file=sys.stderr)
        if args.trace:
            data = {**run_as_dict(run), "context": measures_as_dict(context.measures)}
            print(json.dumps(data, indent=2), file=sys.stderr)
    finally:
        print_effects(before, store.snapshot())
    print(visible_only(run.final_message or ""))
    return 1 if run.stop_reason is StopReason.ERROR else 0


if __name__ == "__main__":
    sys.exit(main())
