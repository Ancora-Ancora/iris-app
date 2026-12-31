"""Entry point: one request, one Run of the agent loop on what the Owner keeps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from iris.accounts import open_accounts
from iris.config import ConfigError, context_policy, load_settings
from iris.files import NotAttachable, check_count, open_files
from iris.gates.approval import ApprovalGate, ask_on_terminal, deny_all
from iris.harness.budget import Meter
from iris.harness.database import DatabaseError
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.loop import AgentLoop
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.problems import one_line
from iris.harness.turn_controller import TurnController
from iris.harness.multimodal import Readings
from iris.kept import open_kept, print_kept_effects
from iris.modes import open_mode
from iris.rag.citations import source_lines
from iris.rag.documents import Documents
from iris.real.pages import page_lines
from iris.real.web_search import web_search
from iris.run_output import context_log, documents_warning, limits_warning, measures_line, print_turn, stop_line
from iris.schemas.context import measures_as_dict
from iris.schemas.run import StopReason, run_as_dict
from iris.schemas.text import visible_only
from iris.tools import build_registry, documents, read_document
from iris.verification.goal import Goal, with_marker, without_marker
from iris.verification.verifier import Verifier
from iris.workspace.workspace import Workspace


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.agent_hello",
        description="Ask IRIS to pursue a request over several Turns (actions are simulated, but the documents created are real files; all is kept on this computer).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print provider, model, identity, each call and the run id to stderr",
    )
    parser.add_argument("--mode", help="Mode to work in (overrides IRIS_MODE)")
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
    parser.add_argument("--verify", action="store_true", help="check whether the task declared finished really is")
    parser.add_argument(
        "--trace", action="store_true", help="print the whole Run as JSON to stderr"
    )
    parser.add_argument(
        "--allegato", action="append", default=[], metavar="FILE",
        help="attach an image or a PDF to the request; once for each file",
    )  # fmt: skip
    parser.add_argument("request", nargs="+", help="the request")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    request = " ".join(args.request)
    try:
        settings = load_settings(
            {
                "mode": args.mode,
                "model": args.model,
                "identity": args.identity,
                "max_turns": args.max_turns,
                "max_seconds": args.max_seconds,
                "max_tokens": args.max_tokens,
            }
        )
        provider = create_provider(settings)
        mode = open_mode(settings)
        kept = open_kept(settings)
        before = kept.snapshot()
        accounts = open_accounts(settings, kept)
        meter = Meter(provider, settings.model)
        web = web_search(settings)
        archive = ContextArchive(settings.max_tool_result_tokens)
        indexed = Documents(settings).now()
        files = open_files(settings)
        reader = read_document.make(
            files, meter, settings.model, Readings(settings.readings_path), settings.ruled_tables
        )
        created: list[Path] = []
        writer = documents.make(
            Workspace.for_user(settings.user, root=settings.files_path), lambda change: created.append(change.path)
        )
        registry = mode.equip(build_registry(
            kept.store, archive, kept.memory, indexed.retriever, web and web(meter), reader, writer
        ))
        gate = ApprovalGate(registry, deny_all if args.nega else ask_on_terminal)
        context = ContextManager(
            with_marker(mode.prompt) if args.verify else mode.prompt,
            context_policy(settings),
            archive,
            complete=meter.complete,
            risk=registry.risk,
            profile=kept.memory.profile_text,
        )
        controller = TurnController(settings.max_turns, settings.max_seconds, settings.max_tokens)
        check_count(len(args.allegato))
        attached = list(dict.fromkeys(files.attach_file(path) for path in args.allegato))
        content = files.content(request, attached)
    except (ConfigError, FileNotFoundError, ValueError, ProviderError, DatabaseError, NotAttachable) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    loop = AgentLoop(
        provider,
        registry,
        gate,
        context,
        controller=controller,
        on_turn=print_turn,
        model=settings.model,
        images=files.image,
    )
    if args.verbose:
        print(
            f"[provider={settings.provider} model={settings.model} "
            f"mode={mode.name} identity={mode.identity_label}]",
            file=sys.stderr,
        )
    for warning in (limits_warning(settings), documents_warning(indexed)):
        if warning:
            print(warning, file=sys.stderr)
    for name in attached:
        print(one_line(f"[attached: {name}]"), file=sys.stderr)
    try:
        try:
            with context_log(args.verbose):
                run = accounts.pursue(loop, meter, content)
        except ConfigError as error:  # e.g. no sign-in, known only at the first request
            print(f"iris: {one_line(str(error))}", file=sys.stderr)
            return 1
        print(stop_line(run), file=sys.stderr)
        for line in source_lines(run.final_message or "", [run]) + page_lines(run.turns):
            print(line, file=sys.stderr)
        if args.verify:
            verified = Verifier().verify(Goal(request), run)
            print(f"verification: {verified.outcome}", file=sys.stderr)
            for failure in verified.failures:
                print(f"  - {failure}", file=sys.stderr)
        if args.verbose:
            print(measures_line(context.measures), file=sys.stderr)
            print(f"[run_id={run.run_id}]", file=sys.stderr)
        if args.trace:
            data = {**run_as_dict(run), "context": measures_as_dict(context.measures)}
            print(json.dumps(data, indent=2), file=sys.stderr)
    finally:
        print_kept_effects(kept, before, created)
    print(visible_only(without_marker(run.final_message or "")))
    return 1 if run.stop_reason is StopReason.ERROR else 0


if __name__ == "__main__":
    sys.exit(main())
