"""Entry point: one request, one Turn with IRIS's Tools on a new Mock store."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

from iris.config import ConfigError, load_settings
from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.now import date_line, local_now
from iris.harness.problems import one_line
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.tool_turn import run_turn
from iris.mock_backend.store import Store
from iris.schemas.text import visible_only
from iris.tools import build_registry

_TURN_LOGGER = "iris.harness.tool_turn"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.tools_hello",
        description="Ask IRIS for something it can do with its tools (simulated, not kept).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print provider, model, identity and each call to stderr",
    )
    parser.add_argument("--model", help="model name (overrides IRIS_MODEL)")
    parser.add_argument("--identity", help="identity file (overrides IRIS_IDENTITY)")
    parser.add_argument(
        "--nega",
        action="store_true",
        help="deny every critical call without asking",
    )
    parser.add_argument("request", nargs="+", help="the request")
    return parser.parse_args(argv)


def _now() -> datetime:
    """The current local date and time, with UTC offset, to the second."""
    return local_now()


def build_messages(identity: str, request: str, now: datetime) -> list[dict[str, str]]:
    system = f"{identity}\n\n{date_line(now)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def _effect_lines(before: dict, after: dict) -> list[str]:
    def added(kind: str) -> list[dict]:
        return [item for item in after[kind] if item not in before[kind]]

    lines = [f"note {n['id']}: {n['content']}" for n in added("notes")]
    lines += [f"reminder {r['id']}: {r['text']}, due {r['due_at']}" for r in added("reminders")]
    lines += [
        f"message {m['id']} to {m['name']}, {m['channel']}, {m['address']}: {m['text']}"
        for m in added("messages")
    ]
    return [one_line(line) for line in lines]


def _print_effects(before: dict, after: dict) -> None:
    lines = _effect_lines(before, after)
    if not lines:
        print("[no effects]", file=sys.stderr)
        return
    print("[effects, simulated and not kept]", file=sys.stderr)
    for line in lines:
        print(f"  {line}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    request = " ".join(args.request)
    logger = logging.getLogger(_TURN_LOGGER)
    try:
        settings = load_settings({"model": args.model, "identity": args.identity})
        provider = create_provider(settings)
        identity = load_system_prompt(str(settings.identity_path))
        store = Store()
        registry = build_registry(store)
        gate = ApprovalGate(registry, deny_all if args.nega else ask_on_terminal)
        messages = build_messages(identity, request, _now())
        if args.verbose:
            print(
                f"[provider={settings.provider} model={settings.model} "
                f"identity={settings.identity_label}]",
                file=sys.stderr,
            )
        handler = None
        saved_level = logger.level
        if args.verbose:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("[%(message)s]"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        before = store.snapshot()
        try:
            result = run_turn(provider, messages, registry, gate)
        finally:
            if handler is not None:
                logger.removeHandler(handler)
            logger.setLevel(saved_level)
            _print_effects(before, store.snapshot())
    except (ConfigError, FileNotFoundError, ValueError, ProviderError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    print(visible_only(result.answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
