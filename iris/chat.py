"""Entry point: a Conversation at the terminal, one Run of the agent loop for each message."""

from __future__ import annotations

import argparse
import io
import os
import re
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path

try:
    import readline  # noqa: F401  importing it gives `input` line editing and history
except ImportError:  # e.g. Windows, whose terminal edits the line itself
    pass

from iris.accounts import open_accounts
from iris.config import ConfigError, Settings, context_policy, load_settings
from iris.effects import path_shown
from iris.exchange import Exchange, Limits, read_exchanges
from iris.files import Files, NotAttachable, check_count, open_files
from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all
from iris.harness.budget import Meter
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import DatabaseError
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.loop import AgentLoop
from iris.harness.multimodal import Readings
from iris.harness.problems import one_line
from iris.harness.state_manager import Changed, Checkpoint, StateManager
from iris.harness.turn_controller import TurnController
from iris.kept import Kept, checkpoint, memory_lines, open_kept, print_kept_effects
from iris.modes import Mode, open_mode
from iris.rag.citations import source_lines
from iris.rag.documents import Documents, Indexed
from iris.real.pages import page_lines
from iris.real.web_search import web_search
from iris.run_output import context_log, documents_warning, limits_warning, measures_line, print_turn, stop_line
from iris.schemas.context import BUDGET_EXCEEDED
from iris.schemas.effect import FileChange
from iris.schemas.media import Content
from iris.schemas.run import AgentRun, StopReason
from iris.schemas.text import is_blank, visible_only, writable
from iris.tools import build_registry, documents, read_document
from iris.verification.goal import without_marker
from iris.workspace.workspace import Workspace

_Pursue = Callable[[Content], AgentRun]

_PROMPT = "you> "
_PROTECT = "!"
_EXIT = "/exit"
_MEASURES = "/context"
_MEMORY = "/memory"
_ATTACH = "/attach"
_SAVE = "/save"
_SAVED = "/saved"
_KNOWN = f"{_ATTACH} file, {_MEASURES}, {_MEMORY}, {_SAVE} name, {_SAVED} or {_EXIT}"
_COMMAND = re.compile(r"/[^\s/]*")  # `/etc/hosts what is it?` is a message
_CONTEXT_FULL = "[the context is full: write a shorter message or open a new chat]"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.chat",
        description="Talk with IRIS, one message per line (actions are simulated, but the documents created are real files; saved conversations, notes, reminders and memory are kept on this computer).",
        epilog=f"{_PROTECT}text keeps a message in the context for the whole chat; "
        f"{_ATTACH} file sends an image or a PDF with the next message; "
        f"{_MEASURES} shows the measures of the context, {_MEMORY} what IRIS remembers; "
        f"{_SAVE} name saves the conversation, {_SAVED} lists the saved ones; {_EXIT} or Ctrl-C ends.",
    )
    parser.add_argument("--mode", help="Mode to work in (overrides IRIS_MODE)")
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
    parser.add_argument("--resume", metavar="NAME", help="go on with a saved conversation")
    return parser.parse_args(argv)


class _Conversation:
    """What the chat needs to save its Conversation: the name it has, and what the person saw."""

    def __init__(
        self,
        states: StateManager,
        context: ContextManager,
        archive: ContextArchive,
        limits: Limits,
        found: Checkpoint | None,
        mode: str,
    ) -> None:
        self._states = states
        self._context = context
        self._archive = archive
        self._limits = limits
        self._mode = mode  # the one in use, not that of a Conversation taken up again
        self._name = None if found is None else found.state.session_id
        # When each name of this Conversation was last saved here.
        self._saved_at = {} if found is None else {found.state.session_id: found.state.updated_at}
        self._title = None if found is None else found.title
        self._exchanges = [] if found is None else list(read_exchanges(found.record))
        if found is not None:
            context.resume(found.state.messages, [e.run for e in self._exchanges if e.run is not None])

    def add(self, request: str, protected: bool, run: AgentRun, attached: tuple[str, ...]) -> None:
        self._exchanges.append(
            Exchange(
                request, protected, tuple(run.turns), run,
                limits=self._limits, attachments=attached, mode=self._mode,
            )  # fmt: skip
        )

    def sources(self, run: AgentRun) -> list[str]:
        """The Citations of its answer, checked on what the whole Conversation found, and its pages of the web."""
        runs = [e.run for e in self._exchanges if e.run is not None]
        return source_lines(run.final_message or "", runs) + page_lines(run.turns)

    def save(self, name: str) -> str:
        """Save under the name, or under the one it has when blank; the line to show."""
        name = name or self._name or ""
        if not name:
            return f"iris: not saved: write {_SAVE} and a name"
        if not self._context.conversation():
            return "iris: not saved: the conversation is empty"
        try:
            now = checkpoint(name, self._context, self._archive, self._title, self._exchanges)
            self._saved_at[name] = self._states.write(now, self._saved_at.get(name))
        except Changed:
            if name in self._saved_at:
                return f"iris: not saved: {one_line(name)} was changed by another program: write {_SAVE} and a new name"
            return f"iris: not saved: another conversation is saved as {one_line(name)}"
        except (ValueError, DatabaseError) as error:
            return f"iris: not saved: {one_line(str(error))}"
        self._name, self._title = name, now.title
        return f"[saved as {one_line(name)}: go on with --resume]"

    def saved(self) -> list[str]:
        try:
            lines = [
                one_line(f"{s.updated_at.astimezone():%Y-%m-%d %H:%M} {s.session_id}: {s.title}")
                for s in self._states.saved()
            ]
        except DatabaseError as error:
            return [f"iris: {one_line(str(error))}"]
        return lines or ["no saved conversations"]


def _resumed(kept: Kept, name: str, max_read_tokens: int) -> Checkpoint:
    found = kept.states.read(name, max_read_tokens)
    if found is None:
        raise ConfigError(f"no conversation is saved as {name}")
    return found


def _open(
    args: argparse.Namespace, created: list[Path]
) -> tuple[Settings, Mode, Kept, ContextManager, _Pursue, _Conversation, Indexed, Files]:
    """What the whole chat shares, from the options and the environment; `created` gets each document."""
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
    mode = open_mode(settings)
    kept = open_kept(settings)
    limit = settings.max_tool_result_tokens
    found = None if args.resume is None else _resumed(kept, args.resume, limit)
    accounts = open_accounts(settings, kept)
    meter = Meter(provider, settings.model)
    web = web_search(settings)
    archive = ContextArchive(limit) if found is None else found.archive
    indexed = Documents(settings).now()
    files = open_files(settings)
    reader = read_document.make(
        files, meter, settings.model, Readings(settings.readings_path), settings.ruled_tables
    )

    def said(change: FileChange) -> None:
        created.append(change.path)
        print(f"[document created: {path_shown(change.path)}]", file=sys.stderr)

    writer = documents.make(Workspace.for_user(settings.user, root=settings.files_path), said)
    registry = mode.equip(build_registry(
        kept.store, archive, kept.memory, indexed.retriever, web and web(meter), reader, writer
    ))
    gate = ApprovalGate(registry, deny_all if args.nega else ask_on_terminal)
    context = ContextManager(
        mode.prompt,
        context_policy(settings),
        archive,
        complete=meter.complete,
        risk=registry.risk,
        profile=kept.memory.profile_text,
    )
    limits = Limits(settings.max_turns, settings.max_seconds, settings.max_tokens)
    conversation = _Conversation(kept.states, context, archive, limits, found, mode.name)
    controller = TurnController(settings.max_turns, settings.max_seconds, settings.max_tokens)
    loop = AgentLoop(
        provider, registry, gate, context, controller=controller, on_turn=print_turn, model=settings.model,
        images=files.image,
    )

    def pursue(content: Content) -> AgentRun:
        return accounts.pursue(loop, meter, content)

    return settings, mode, kept, context, pursue, conversation, indexed, files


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
    return writable(line).strip()


def _show(run: AgentRun, context: ContextManager, sources: list[str], verbose: bool) -> None:
    print(visible_only(without_marker(run.final_message or "")), flush=True)
    for line in sources:
        print(line, file=sys.stderr)
    if run.stop_reason is not StopReason.COMPLETED:
        print(stop_line(run), file=sys.stderr)
    if verbose:
        print(measures_line(context.measures), file=sys.stderr)
    if (run.stop_detail or "").startswith(BUDGET_EXCEEDED):
        print(_CONTEXT_FULL, file=sys.stderr)


def _attach(files: Files, path: str, waiting: list[str]) -> str:
    """Add the file to those of the next request; the line to show."""
    if len(path) > 1 and path[0] == path[-1] and path[0] in "'\"":  # as a terminal pastes a file dropped on it
        path = path[1:-1]
    try:
        if not path:
            raise NotAttachable(f"write {_ATTACH} and a file", "missing")
        check_count(len(waiting) + 1)  # before a copy is kept
        name = files.attach_file(os.path.expanduser(path))
        if name not in waiting:
            waiting.append(name)
    except NotAttachable as error:
        return f"iris: not attached: {one_line(str(error))}"
    return one_line(f"[attached: {name}]")


def _converse(
    kept: Kept,
    context: ContextManager,
    pursue: _Pursue,
    conversation: _Conversation,
    files: Files,
    verbose: bool,
) -> None:
    """Pursue each line as a request of one Conversation, until `/exit` or the end of the input."""
    waiting: list[str] = []  # the files for the next request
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
        if line == _SAVED:
            for shown in conversation.saved():
                print(shown, file=sys.stderr)
            continue
        if line.split(maxsplit=1)[:1] == [_SAVE]:
            print(conversation.save(line.removeprefix(_SAVE).strip()), file=sys.stderr)
            continue
        if line.split(maxsplit=1)[:1] == [_ATTACH]:
            print(_attach(files, line.removeprefix(_ATTACH).strip(), waiting), file=sys.stderr)
            continue
        if _COMMAND.fullmatch(line):
            print(
                f"unknown command {one_line(line)}: use {_KNOWN}",
                file=sys.stderr,
            )
            continue
        protected = line.startswith(_PROTECT)
        request = line.removeprefix(_PROTECT).strip()
        if is_blank(request):
            continue
        attached, waiting = tuple(waiting), []
        try:
            content = files.content(request, attached)
        except NotAttachable as error:  # deleted since it was attached
            print(f"iris: not sent: {one_line(str(error))}", file=sys.stderr)
            continue
        if protected:
            print("[protected]", file=sys.stderr)
        run = pursue(content)
        context.keep(run, protected=protected)
        conversation.add(request, protected, run, attached)
        _show(run, context, conversation.sources(run), verbose)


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
    created: list[Path] = []
    try:
        settings, mode, kept, context, pursue, conversation, indexed, files = _open(args, created)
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
                    f"mode={mode.name} identity={mode.identity_label}]",
                    file=sys.stderr,
                )
            if args.resume is not None:
                print(f"[resumed {one_line(args.resume)}]", file=sys.stderr)
            for warning in (limits_warning(settings), documents_warning(indexed)):
                if warning:
                    print(warning, file=sys.stderr)
            with context_log(args.verbose):
                _converse(kept, context, pursue, conversation, files, args.verbose)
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
        print_kept_effects(kept, before, created)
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
