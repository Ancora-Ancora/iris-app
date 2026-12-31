"""Demo of the page: a simulated model, no key, no network.

    python -m iris.demo_pagina               # then open http://localhost:8700
    python -m iris.demo_pagina --port 8800

The model is simulated: its answer depends only on the messages it is sent. The requests to try are
in `REQUESTS`, `MEMORY_REQUEST`, `KNOWLEDGE_REQUEST`, `TABLE_REQUEST` and `DOCUMENT_REQUEST`, which creates
a PDF in a folder thrown away at the end; with an image or a PDF attached, any text gets an answer about the
files; any other gets one that says so. `SKILL_REQUEST` loads a Skill of the Mode in use: sent again after
the Mode is changed in `Impostazioni`, it loads the other one's and is answered in its manner. The Context
budget is small, so that a summary of the Conversation is written once the seven of `REQUESTS` are sent, in
any order.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from iris.accounts import Accounts
from iris.config import ConfigError, Settings, load_settings
from iris.files import Files
from iris.harness.compaction import PENDING_INSTRUCTIONS, SUMMARY_INSTRUCTIONS
from iris.harness.database import Database
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.images import Prepared, prepare
from iris.harness.multimodal import INSTRUCTION
from iris.harness.problems import one_line
from iris.harness.tokens import estimate, tools_tokens
from iris.harness.tool_turn import DENIED
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.live_conversation import LiveConversation
from iris.modes import open_mode
from iris.rag.documents import Documents
from iris.rag.index import DocumentIndex
from iris.rag.ingest import ingest
from iris.rag.scripted import WordEmbeddings
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Price, ToolCall, Usage
from iris.schemas.tools import ToolSpec
from iris.planning import todos
from iris.tools import documents as document_tool, files as file_tools
from iris.tools import load_skill, read_document, search_docs
from iris.web.server import open_socket, parse_port, serve
from iris.workspace.workspace import Workspace

REQUESTS: tuple[str, ...] = (
    "Cerca una ricetta e salvala in una nota",
    "Ricordami di chiamare il dentista",
    "Scrivi a Marta che arrivo alle 8",
    "Continua a cercare finché non ti fermi",
    "Fai finta che il modello non risponda",
    "Raccontami una storia lunga",
    "Salva la ricetta e scrivi a Marta",
)
_RECIPE, _REMINDER, _MESSAGE, _ENDLESS, _FAILURE, _STORY, _RECIPE_AND_MESSAGE = REQUESTS
MEMORY_REQUEST = "Vivo a Valencia, sono vegana e il 3 marzo ho la dentista"  # for the view of the memory
KNOWLEDGE_REQUEST = "Quanti giorni posso lavorare da casa?"  # one Citation holds, the other does not
TABLE_REQUEST = "Quanta autonomia ha la VB-10 X in modalità Tour?"  # a row of a table, a sentence, words not there
DOCUMENT_REQUEST = "Preparami un riepilogo in PDF"  # the second time its name is taken
# A list to buy in one Mode, the minutes of a decision in the other.
SKILL_REQUEST = "Abbiamo deciso che venerdì si cucina il risotto per quattro: cosa c'è da fare?"
_MODES = ("personal", "professional")
_REPORT = """# Riepilogo

Un documento di prova, scritto dal **modello simulato**.

- Una ricetta: risotto ai funghi
- Un promemoria: chiamare il dentista
- Un messaggio a Marta: arrivo alle 8

| Voce | Quanto |
|---|---|
| Spesa per la cena | 12 € |
| Perché così poco? | I funghi c'erano già |
"""
_DOCUMENTS = {
    "lavoro-da-casa.md": "---\ndate: 2025-03-10\n---\nDa casa si può lavorare tre giorni a settimana, dal primo giorno.",
    "lavoro-da-casa-prima.md": "---\ndate: 2023-02-01\n---\nDa casa si può lavorare due giorni a settimana, dopo sei mesi.",
    "note/mensa.md": "La mensa è aperta dalle 12 alle 14 e resta chiusa in agosto.",
    "scheda.md": (
        "---\ndate: 2025-05-12\n---\nLa batteria si ricarica in quattro ore.\n\n"
        "| Modalità | VB-10 | VB-10 X |\n|---|---|---|\n| Eco | 150 km | 180 km |\n| Tour | 95 km | 115 km |"
    ),
}
_MAX_TURNS = 4
_MODEL = "simulato"
_DATE_LINE = re.compile(r"\ACurrent date and time: [^\n]*\n\n")  # what the Context puts before the request
# What a request may hold besides the longer prompt of the two Modes and the Tools added to the plain
# ones, which are counted in `demo_live`. Measured in both Modes on random samples of the 5040 orders of
# the seven requests, without documents, files and workspace: at 3700 all 800 summarise and none
# restarts, nor do twenty requests in a row or a Skill asked again. In samples of 150, at 3300 and 3400 a
# Skill asked after twenty requests restarts, at 4000 nothing is amiss, at 4100 some orders of the
# personal Mode are not summarised.
_BUDGET = 3700
# A loaded Skill is long: with the usual six latest messages kept whole, asking for it again restarts.
_KEEP_RECENT = 4


def _tool_tokens(spec: ToolSpec) -> int:
    """What a Tool adds to each request."""
    return tools_tokens([{"name": spec.name, "description": spec.description, "parameters": spec.parameters}])


_IMAGE_SIDE = 512  # pixels: a photo as it is would take the whole budget
_ATTACHED = re.compile(r"\[(image|attached): ([^;\]]+)")
_TRANSCRIPTION = "Trascrizione simulata: questa pagina è stata guardata come immagine."
_SUMMARY = "Riassunto simulato: la persona ha chiesto ricette, promemoria, messaggi e storie."
_STORY_TEXT = "\n\n".join(
    f"Capitolo {number}. C'era una volta un assistente che teneva un taccuino sulla scrivania "
    "e vi scriveva ogni cosa che gli era stata chiesta, con pazienza e senza fretta. "
    "Ogni mattina apriva la finestra, guardava il cortile e rileggeva le note del giorno prima."
    for number in range(1, 6)
)
_DEFAULT_TEXT = (
    "Sono un modello simulato: rispondo solo a poche richieste. Prova a chiedermi: "
    + "; ".join(f"«{request}»" for request in REQUESTS)
    + "."
)


def _call(name: str, arguments: dict, number: int) -> ToolCall:
    return ToolCall(f"call-{number}", name, json.dumps(arguments, ensure_ascii=False))


def _tool(name: str, arguments: dict, number: int) -> LLMResponse:
    return LLMResponse("", [_call(name, arguments, number)], Usage(100, 20), "tool_calls")


def _after_message(outcome: str) -> LLMResponse:
    """The answer that follows what became of the message: sent, denied by the person, or failed."""
    if outcome.startswith(DENIED):
        return _text("Non ho inviato il messaggio a Marta: hai scelto di non inviarlo.")
    try:
        sent = isinstance(json.loads(outcome), dict)  # the content of a send; an error is text
    except ValueError:
        sent = False
    if sent:
        return _text("Ho inviato il messaggio a Marta.")
    return _text("Non sono riuscita a inviare il messaggio a Marta.")


def _text(text: str) -> LLMResponse:
    return LLMResponse(text, [], Usage(100, 20), "stop")


def _tomorrow_at_nine(today: datetime | None = None) -> datetime:
    """9:00 of the next day, with the offset in force then (it changes with the clocks)."""
    local = today or datetime.now()  # naive, local
    return (local + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0).astimezone()


class DemoProvider(LLMProvider):
    """A model with no state: the answer follows from the last request and the outcomes after it."""

    def __init__(self, pause: float = 1.0) -> None:
        self._pause = pause

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> LLMResponse:
        if not tools and _is_summary_request(messages):
            return _text(_SUMMARY)
        if messages and messages[0]["content"] == INSTRUCTION:
            return _text(_TRANSCRIPTION)
        time.sleep(self._pause)  # so that the steps can be followed on the page
        last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        said = _written(messages[last]["content"]) if last >= 0 else ""
        request = _DATE_LINE.sub("", said, count=1).strip()
        outcomes = [str(m["content"]) for m in messages[last + 1 :] if m["role"] == "tool"]
        if attached := _ATTACHED.findall(said):
            return _about_files(attached, outcomes)
        if request == SKILL_REQUEST:
            return _with_a_skill(str(messages[0]["content"]), outcomes)
        return _answer(request, outcomes)


def _written(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part["type"] == "text")


def _about_files(attached: list[tuple[str, str]], outcomes: list[str]) -> LLMResponse:
    """Read the first PDF and cite it; of the images only the names are known here."""
    pdfs = [name for kind, name in attached if kind == "attached"]
    if pdfs and not outcomes:
        return _tool("read_document", {"path": f"allegati/{pdfs[0]}"}, 1)
    if pdfs:
        try:
            first = json.loads(outcomes[-1])["pages"][0]
        except (ValueError, KeyError, IndexError, TypeError):  # refused, or too long to be given whole
            return _text(f"Non sono riuscita a leggere tutto {pdfs[0]}.")
        words = " ".join(first["text"].split()[:6])
        return _text(f"Ho letto {pdfs[0]}, che comincia così: «{words}» [{first['id']}].")
    names = ", ".join(name for _, name in attached)
    return _text(f"Ho ricevuto {names}. Sono un modello simulato: non so dire cosa si vede.")


def _with_a_skill(system: str, outcomes: list[str]) -> LLMResponse:
    """Load the Skill of the Mode, known by those the system message names, and answer as it does."""
    at_work = "\n- meeting-notes:" in system
    if not outcomes:
        return _tool(load_skill.NAME, {"name": "meeting-notes" if at_work else "shopping-list"}, 1)
    if at_work:
        return _text(
            "Decisione: venerdì risotto per quattro. Da fare: la spesa, entro venerdì; il responsabile "
            "non è indicato. Vuole che Le prepari un promemoria?"
        )
    return _text(
        "Ecco la spesa per il risotto per quattro: 320 g di riso, 300 g di funghi, un litro di brodo "
        "e una cipolla. Dimmi cosa hai già in casa e la accorcio."
    )


class DemoFiles(Files):
    """Those of the demo: an image is shown small, so that it fits the small budget."""

    def image(self, name: str) -> Prepared | None:
        copy = super().image(name)
        return None if copy is None else prepare(copy.data, _IMAGE_SIDE)


def _is_summary_request(messages: list[dict[str, Any]]) -> bool:
    first = str(messages[0]["content"]) if messages and messages[0]["role"] == "system" else ""
    return first in (SUMMARY_INSTRUCTIONS, PENDING_INSTRUCTIONS)


def _answer(request: str, outcomes: list[str]) -> LLMResponse:
    step = len(outcomes)
    if request == _RECIPE:
        if step == 0:
            return _tool("search_web", {"query": "ricetta risotto"}, 1)
        if step == 1:
            note = {"content": "Ricetta: risotto ai funghi (dalla ricerca simulata)", "tags": ["ricette"]}
            return _tool("save_note", note, 2)
        return _text("Ho cercato una ricetta e l'ho salvata in una nota.")
    if request == _REMINDER:
        if step == 0:  # the date has no offset: the Tool refuses it
            due = _tomorrow_at_nine().replace(tzinfo=None).isoformat()
            return _tool("set_reminder", {"text": "Chiamare il dentista", "due_at": due}, 1)
        if step == 1:
            due = _tomorrow_at_nine().isoformat()
            return _tool("set_reminder", {"text": "Chiamare il dentista", "due_at": due}, 2)
        return _text("Ho impostato il promemoria per domani alle 9.")
    if request == _MESSAGE:
        if step == 0:
            message = {"to": "Marta Rossi", "text": "Arrivo alle 8."}
            return _tool("send_message", message, 1)
        return _after_message(outcomes[-1])
    if request == _RECIPE_AND_MESSAGE:
        if step == 0:  # a note and a message in the same Turn
            note = {"content": "Ricetta: risotto ai funghi", "tags": ["ricette"]}
            message = {"to": "Marta Rossi", "text": "Ti ho salvato la ricetta del risotto."}
            calls = [_call("save_note", note, 1), _call("send_message", message, 2)]
            return LLMResponse("", calls, Usage(100, 20), "tool_calls")
        return _after_message(outcomes[-1])
    if request == MEMORY_REQUEST:
        if step == 0:
            profile = {"preferences": {"città": "Valencia", "dieta": "vegana"}}
            memory = {"content": "Visita dalla dentista il 3 marzo", "kind": "event"}
            calls = [_call("update_profile", profile, 1), _call("remember", memory, 2)]
            return LLMResponse("", calls, Usage(100, 20), "tool_calls")
        return _text("Me lo ricorderò: lo trovi in Memoria.")
    if request == KNOWLEDGE_REQUEST:
        if step == 0:
            return _tool("search_docs", {"query": "quanti giorni si può lavorare da casa"}, 1)
        return _text(
            "Tre giorni a settimana: «Da casa si può lavorare tre giorni a settimana» [lavoro-da-casa.md#0]. "
            "Prima, dal 2023, erano due. Il venerdì no: «mai di venerdì» [lavoro-da-casa.md#0]."
        )
    if request == TABLE_REQUEST:
        if step == 0:
            return _tool("search_docs", {"query": "autonomia della VB-10 X in modalità Tour"}, 1)
        return _text(
            "Con la VB-10 X in modalità Tour fai 115 km: «| Tour | 95 km | 115 km |» [scheda.md#0]. "
            "Per il pieno: «La batteria si ricarica in quattro ore» [scheda.md#0]. "
            "In discesa no: «si ricarica anche in discesa» [scheda.md#0]."
        )
    if request == DOCUMENT_REQUEST:
        if step == 0:
            return _tool(document_tool.NAME, {"markdown": _REPORT, "formato": "pdf", "nome": "riepilogo"}, 1)
        if outcomes[-1] == "riepilogo.pdf":
            return _text("Ho preparato il riepilogo: riepilogo.pdf")
        return _text("Non ho creato il documento: c'è già un file con quel nome.")
    if request == _ENDLESS:
        return _tool("search_web", {"query": f"ricetta numero {step + 1}"}, step + 1)
    if request == _FAILURE:
        raise ProviderError("Il modello simulato non risponde.")
    if request == _STORY:
        return _text(_STORY_TEXT)
    return _text(_DEFAULT_TEXT)


def demo_settings() -> Settings:
    """Nothing of the person's: no environment and no `.env`, so neither their Mode nor their Identity."""
    return load_settings(environ={}, env_file=Path(os.devnull))


@contextmanager
def demo_documents() -> Iterator[Documents]:
    """The documents of the demo, in a folder thrown away at the end, with simulated embeddings."""
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as name:
        folder, embeddings = Path(name), WordEmbeddings()
        settings = replace(demo_settings(), index_path=folder / "index")
        for document, text in _DOCUMENTS.items():
            path = folder / document
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
        index = DocumentIndex(settings.index_path, embeddings.name)
        ingest([str(folder / d) for d in _DOCUMENTS], index=index, embeddings=embeddings, root=folder)
        index.close()
        documents = Documents(settings, embeddings)
        try:
            yield documents
        finally:
            documents.close()


def demo_live(pause: float = 1.0, documents: Documents | None = None, **options: Any) -> LiveConversation:
    """The Conversation of the demo: the simulated model, the real identity, a small budget."""
    kept = kept_in(Database())  # in memory: the demo keeps nothing once it ends
    added = [load_skill.SPEC]
    added += [search_docs.SPEC] if documents else []
    added += [read_document.SPEC] if options.get("files") else []
    if workspace := options.get("workspace"):
        added += [document_tool.SPEC, *(spec for spec, _ in file_tools.make(workspace)), todos.SPEC]
    settings = demo_settings()
    # The budget holds for the whole Conversation, so it counts the longer prompt of the two Modes.
    prompt = max(estimate(open_mode(settings, name).prompt) for name in _MODES)
    return LiveConversation(
        DemoProvider(pause),
        open_mode(settings),  # the personal one
        policy=ContextPolicy(
            max_tokens=_BUDGET + prompt + sum(_tool_tokens(spec) for spec in added), keep_recent=_KEEP_RECENT
        ),
        controller=TurnController(max_turns=_MAX_TURNS),
        kept=kept,
        documents=documents,
        accounts=Accounts(kept.runs, _MODEL, prices={_MODEL: Price(Decimal(1), Decimal(4))}),
        **options,
    )


def _ignore_interruptions() -> None:
    """From here on Ctrl-C does not cut the end short; `serve` took the handler over."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _discard_output() -> None:
    """Send what standard output still holds nowhere, so that the flush at exit does not fail."""
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, sys.stdout.fileno())
    os.close(nowhere)


def _run(argv: list[str] | None) -> int:
    with ExitStack() as opened:
        return _serve(argv, opened)


def _serve(argv: list[str] | None, opened: ExitStack) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.demo_pagina",
        description="The page of IRIS with a simulated model: no key, no network.",
    )
    parser.add_argument("--port", help="port of the page, from 1024 to 65535 (default 8700)")
    args = parser.parse_args(argv)
    try:
        port = parse_port(args.port)
        listener = open_socket(port)
        folder = Path(opened.enter_context(tempfile.TemporaryDirectory(prefix="iris-demo-")))
        files, workspace = DemoFiles(folder, "local"), Workspace.for_user("local", root=folder)
        live = demo_live(documents=opened.enter_context(demo_documents()), files=files, workspace=workspace)
        settings = demo_settings()  # where the page finds the Modes
    except ConfigError as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # nothing was served yet
        _ignore_interruptions()
        return 0
    try:
        try:
            print("The model is simulated: no key and no network, nothing is kept once it ends. Requests to try:", file=sys.stderr)
            for request in (*REQUESTS, SKILL_REQUEST, MEMORY_REQUEST, KNOWLEDGE_REQUEST, TABLE_REQUEST, DOCUMENT_REQUEST):
                print(f"  {request}", file=sys.stderr)
            print("  any text with an image or a PDF attached", file=sys.stderr)
            serve(live, listener, port, files, workspace, settings)
        finally:
            _ignore_interruptions()
    except KeyboardInterrupt:
        pass
    except BrokenPipeError:  # nobody can read the address, e.g. `| true`
        _discard_output()
    finally:
        live.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    handler = signal.getsignal(signal.SIGINT)
    try:
        return _run(argv)
    finally:
        if signal.getsignal(signal.SIGINT) is not handler:
            signal.signal(signal.SIGINT, handler)


if __name__ == "__main__":
    # Not `main`: the process is about to end, and an interruption would print a stack trace.
    sys.exit(_run(None))
