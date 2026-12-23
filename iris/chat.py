"""Entry point: a Conversation at the terminal, one Run of the agent loop for each message."""

from __future__ import annotations

import argparse
import io
import os
import re
import signal
import sys
import threading

try:
    import readline  # noqa: F401  importing it gives `input` line editing and history
except ImportError:  # e.g. Windows, whose terminal edits the line itself
    pass

from iris.config import ConfigError, Settings, context_policy, load_settings
from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import DatabaseError
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.loop import AgentLoop
from iris.harness.problems import one_line
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.turn_controller import TurnController
from iris.kept import Kept, memory_lines, open_kept, print_kept_effects
from iris.run_output import context_log, limits_warning, measures_line, print_turn, stop_line
from iris.schemas.context import BUDGET_EXCEEDED
from iris.schemas.run import AgentRun, StopReason
from iris.schemas.text import is_blank, visible_only
from iris.tools import build_registry

_PROMPT = "you> "
_PROTECT = "!"
_EXIT = "/exit"
_MEASURES = "/context"
_MEMORY = "/memory"
_COMMAND = re.compile(r"/[^\s/]*")  # `/etc/hosts what is it?` is a message
_SURROGATES = re.compile("[\ud800-\udfff]")
_CONTEXT_FULL = "[the context is full: write a shorter message or open a new chat]"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.chat",
        description="Talk with IRIS, one message per line (actions are simulated; notes, reminders and memory are kept on this computer).",
        epilog=f"{_PROTECT}text keeps a message in the context for the whole chat; "
        f"{_MEASURES} shows the measures of the context, {_MEMORY} what IRIS remembers; {_EXIT} or Ctrl-C ends.",
    )
    parser.add_argument("--model", help="model name (overrides IRIS_MODEL)")
    parser.add_argument("--identity", help="identity file (overrides IRIS_IDENTITY)")
    parser.add_argument(
        "--nega", action="store_true", help="deny every critical call without asking"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print provider, model, identity, each call and the measures of the context to stderr",
    )
    parser.add_argument("--max-turns", help="most Turns of each Run (overrides IRIS_MAX_TURNS)")
    parser.add_argument(
        "--max-seconds", help="most seconds of each Run (overrides IRIS_MAX_SECONDS)"
    )
    parser.add_argument(
        "--max-tokens", help="most tokens of each Run (overrides IRIS_MAX_TOKENS)"
    )
    parser.add_argument(
        "--budget", help="most tokens of one request (overrides IRIS_CONTEXT_MAX_TOKENS)"
    )
    return parser.parse_args(argv)


def _open(args: argparse.Namespace) -> tuple[Settings, Kept, ContextManager, AgentLoop]:
    """What the whole chat shares, from the options and the environment."""
    settings = load_settings(
        {
            "model": args.model,
            "identity": args.identity,
            "max_turns": args.max_turns,
            "max_seconds": args.max_seconds,
            "max_tokens": args.max_tokens,
            "context_max_tokens": args.budget,
        }
    )
    provider = create_provider(settings)
    identity = load_system_prompt(str(settings.identity_path))
    kept = open_kept(settings)
    archive = ContextArchive(settings.max_tool_result_tokens)
    registry = build_registry(kept.store, archive, kept.memory)
    gate = ApprovalGate(registry, deny_all if args.nega else ask_on_terminal)
    context = ContextManager(
        identity,
        context_policy(settings),
        archive,
        complete=provider.complete,
        risk=registry.risk,
        profile=kept.memory.profile_text,
    )
    controller = TurnController(settings.max_turns, settings.max_seconds, settings.max_tokens)
    loop = AgentLoop(provider, registry, gate, context, controller=controller, on_turn=print_turn)
    return settings, kept, context, loop


def _ask_line() -> str:
    """One line typed at the terminal; the prompt never enters a redirected standard output."""
    if sys.stdout.isatty():
        return input(_PROMPT)
    print(_PROMPT, end="", file=sys.stderr, flush=True)
    return input()


def _next_line() -> str | None:
    """The next line without surrounding blanks, or None at the end of the input or with no output."""
    if sys.stdin is None or sys.stdout is None:
        return None
    if sys.stdin.isatty():
        try:
            line = _ask_line()
        except EOFError:
            print(file=sys.stderr)  # what follows starts on its own line, not after the prompt
            return None
    else:
        line = sys.stdin.readline()
        if not line:
            return None
    return _SURROGATES.sub("\ufffd", line).strip()


def _show(run: AgentRun, context: ContextManager, verbose: bool) -> None:
    print(visible_only(run.final_message or ""), flush=True)
    if run.stop_reason is not StopReason.COMPLETED:
        print(stop_line(run), file=sys.stderr)
    if verbose:
        print(measures_line(context.measures), file=sys.stderr)
    if (run.stop_detail or "").startswith(BUDGET_EXCEEDED):
        print(_CONTEXT_FULL, file=sys.stderr)


def _converse(kept: Kept, context: ContextManager, loop: AgentLoop, verbose: bool) -> None:
    """Pursue each line as a request of one Conversation, until `/exit` or the end of the input."""
    while (line := _next_line()) is not None:
        if line == _EXIT:
            return
        if line == _MEASURES:
            print(measures_line(context.measures), file=sys.stderr)
            continue
        if line == _MEMORY:
            for shown in memory_lines(kept.memory):
                print(shown, file=sys.stderr)
            continue
        if _COMMAND.fullmatch(line):
            print(
                f"unknown command {one_line(line)}: use {_MEASURES}, {_MEMORY} or {_EXIT}",
                file=sys.stderr,
            )
            continue
        protected = line.startswith(_PROTECT)
        request = line.removeprefix(_PROTECT).strip()
        if is_blank(request):
            continue
        if protected:
            print("[protected]", file=sys.stderr)
        run = loop.run(request)
        context.keep(run, protected=protected)
        _show(run, context, verbose)


def _ignore_interruptions() -> None:
    """From here on Ctrl-C does not cut the end short; `main` restores the handler."""
    if threading.current_thread() is threading.main_thread():  # no other thread may set it
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def _discard_output() -> None:
    """Send what standard output still holds nowhere, so that the flush at exit does not fail."""
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, sys.stdout.fileno())
    os.close(nowhere)


def _chat(args: argparse.Namespace) -> int:
    try:
        settings, kept, context, loop = _open(args)
        before = kept.snapshot()
    except (ConfigError, FileNotFoundError, ValueError, ProviderError, DatabaseError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        _ignore_interruptions()
        print("[no effects]", file=sys.stderr)  # no message was sent yet
        return 0
    for stream in (sys.stdin, sys.stdout):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")  # text it cannot hold does not end the chat
    try:
        try:
            if args.verbose:
                print(
                    f"[provider={settings.provider} model={settings.model} "
                    f"identity={settings.identity_label}]",
                    file=sys.stderr,
                )
            warning = limits_warning(settings)
            if warning:
                print(warning, file=sys.stderr)
            with context_log(args.verbose):
                _converse(kept, context, loop, args.verbose)
        finally:
            _ignore_interruptions()
    except KeyboardInterrupt:
        print(file=sys.stderr)  # the terminal leaves the cursor after the prompt or `^C`
    except BrokenPipeError:  # nobody reads the answers any more, e.g. `| head -1`
        _discard_output()
    except ConfigError as error:  # e.g. no sign-in, known only at the first request
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    finally:
        print_kept_effects(kept, before)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    handler = signal.getsignal(signal.SIGINT)
    try:
        return _chat(args)
    finally:
        if signal.getsignal(signal.SIGINT) is not handler:
            signal.signal(signal.SIGINT, handler)


if __name__ == "__main__":
    sys.exit(main())
