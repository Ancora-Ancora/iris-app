"""Entry point: the page of one Conversation, served to this computer until Ctrl-C."""

from __future__ import annotations

import argparse
import io
import logging
import os
import signal
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stderr
from dataclasses import replace

from iris.accounts import open_accounts
from iris.config import ConfigError, Settings, context_policy, load_settings
from iris.effects import print_effects, print_files
from iris.files import open_files
from iris.harness.multimodal import Readings
from iris.harness.database import DatabaseError
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.problems import one_line
from iris.harness.turn_controller import TurnController
from iris.kept import Choices, open_kept
from iris.live_conversation import LiveConversation
from iris.mock_backend.store import Store
from iris.modes import Mode, open_mode
from iris.rag.documents import Documents
from iris.real.web_search import web_search
from iris.run_output import context_log, documents_warning, limits_warning, measures_line, stop_line
from iris.schemas.context import BUDGET_EXCEEDED, ContextMeasures
from iris.schemas.effect import FileChange
from iris.schemas.run import AgentRun, StopReason
from iris.web.server import open_socket, parse_port, serve
from iris.workspace.workspace import Workspace


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.web",
        description="Talk with IRIS in a page of this computer (actions are simulated, but the files it writes and deletes are real; conversations, notes, reminders and memory are kept on this computer).",
        epilog="A message is sent, simulated, only after a yes in the page. A file is replaced or deleted only "
        "after one too. Ctrl-C ends.",
    )
    parser.add_argument("--port", help="port of the page, from 1024 to 65535 (default 8700)")
    parser.add_argument("--mode", help="Mode to start in (overrides IRIS_MODE and the one chosen in the page)")
    parser.add_argument("--model", help="model name (overrides IRIS_MODEL)")
    parser.add_argument("--identity", help="identity file (overrides IRIS_IDENTITY)")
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


_LIMITS = (StopReason.MAX_TURNS, StopReason.MAX_TIME, StopReason.MAX_COST)


def _without_provider_text(run: AgentRun) -> AgentRun:
    """The Run with its stop detail only when that is ours: an error text may repeat the request."""
    ours = run.stop_reason in _LIMITS or (run.stop_detail or "").startswith(BUDGET_EXCEEDED)
    return run if ours else replace(run, stop_detail=None)


@contextmanager
def _loop_faults_only() -> Iterator[None]:
    """Of what the loop logs, let through only the faults.

    Its warning about the final request after a denial holds the text of the provider's error.
    The other logs of the harness name the type of an error only.
    """

    def wanted(record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR

    logger = logging.getLogger("iris.harness.loop")
    logger.addFilter(wanted)
    try:
        yield
    finally:
        logger.removeFilter(wanted)


class _Report:
    """What standard error gets about the Runs, each in its thread, and then about the end.

    Each record goes out in one write, so that the lines of other threads cannot come inside it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ended = False

    def run_ended(self, run: AgentRun, measures: ContextMeasures) -> None:
        with self._lock:
            if not self._ended:  # else its thread was late: the effects are the last thing said
                stop = stop_line(_without_provider_text(run))
                print(f"{stop}\n{measures_line(measures)}\n", end="", file=sys.stderr)

    def end(self, before: dict, after: dict, files: Sequence[FileChange] = ()) -> None:
        with self._lock:
            self._ended = True
            text = io.StringIO()
            with redirect_stderr(text):
                print_effects(before, after, kept=True, files=files)
            # The first line break is for the terminal, which leaves the cursor after `^C`.
            print(f"\n{text.getvalue()}", end="", file=sys.stderr)


def _ignore_interruptions() -> None:
    """From here on Ctrl-C does not cut the end short; `main` restores the handler for its caller."""
    if threading.current_thread() is threading.main_thread():  # no other thread may set it
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def _discard_output() -> None:
    """Send what standard output still holds nowhere, so that the flush at exit does not fail."""
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, sys.stdout.fileno())
    os.close(nowhere)


def _chosen_mode(settings: Settings, choices: Choices) -> tuple[Mode, str | None]:
    """The Mode last chosen in the page, else the default one, with a warning if it cannot be used."""
    chosen = choices.mode()
    if chosen is None:
        return open_mode(settings), None
    try:
        return open_mode(settings, chosen), None
    except ConfigError as error:
        warning = f"iris: warning: the mode chosen in the page, {chosen}, cannot be used: {error}"
        return open_mode(settings), one_line(warning)


def _run(args: argparse.Namespace) -> int:
    """The whole command; on return interruptions are ignored."""
    report = _Report()
    try:
        settings = load_settings(
            {
                "mode": args.mode,
                "model": args.model,
                "identity": args.identity,
                "max_turns": args.max_turns,
                "max_seconds": args.max_seconds,
                "max_tokens": args.max_tokens,
                "context_max_tokens": args.budget,
            }
        )
        provider = create_provider(settings)
        port = parse_port(args.port)  # before the file of the memory is made
        if settings.mode is None:
            kept = open_kept(settings)
            mode, mode_warning = _chosen_mode(settings, kept.choices)
        else:  # opened before the file of the memory is made
            mode, mode_warning = open_mode(settings), None
            kept = open_kept(settings)
        documents = Documents(settings)
        indexed = documents.now()
        files = open_files(settings)
        workspace = Workspace.for_user(settings.user, root=settings.files_path)
        live = LiveConversation(
            provider,
            mode,
            policy=context_policy(settings),
            controller=TurnController(
                settings.max_turns, settings.max_seconds, settings.max_tokens
            ),
            kept=kept,
            accounts=open_accounts(settings, kept),
            documents=documents,
            web=web_search(settings),
            files=files,
            readings=Readings(settings.readings_path),
            workspace=workspace,
            on_run=report.run_ended if args.verbose else None,
            ruled_tables=settings.ruled_tables,
        )
        listener = open_socket(port)
    except (ConfigError, FileNotFoundError, ValueError, ProviderError, DatabaseError) as error:
        _ignore_interruptions()
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # no request was possible yet: the effects are those of a new store
        _ignore_interruptions()
        store = Store().snapshot()
        report.end(store, store)
        return 0
    with context_log(args.verbose), _loop_faults_only():
        try:
            try:
                if args.verbose:
                    print(
                        f"[provider={settings.provider} model={settings.model} "
                        f"mode={mode.name} identity={mode.identity_label}]",
                        file=sys.stderr,
                    )
                for warning in (mode_warning, limits_warning(settings), documents_warning(indexed)):
                    if warning:
                        print(warning, file=sys.stderr)
                serve(live, listener, port, files, workspace, settings)
            finally:
                _ignore_interruptions()
        except KeyboardInterrupt:
            pass
        except BrokenPipeError:  # nobody can read the address, e.g. `| true`
            _discard_output()
        finally:
            try:
                report.end(*live.close(), live.files())
            except DatabaseError as error:
                print(f"\niris: the effects are not known: {one_line(str(error))}", file=sys.stderr)
                print_files(live.files())
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    handler = signal.getsignal(signal.SIGINT)
    try:
        return _run(args)
    finally:
        if signal.getsignal(signal.SIGINT) is not handler:
            signal.signal(signal.SIGINT, handler)


if __name__ == "__main__":
    # Not `main`: the process is about to end, and an interruption would print a stack trace.
    sys.exit(_run(_parse_args(None)))
