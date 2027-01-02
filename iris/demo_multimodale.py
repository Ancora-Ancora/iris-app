"""Demo of the multimodal step: no key, no network, a simulated model.

    python -m iris.demo_multimodale             # the two Readings of a document
    python -m iris.demo_multimodale cartella    # five paths on a Workspace: one allowed, four refused
    python -m iris.demo_multimodale documenti   # a PDF and a DOCX created, then the same name again, asked and denied
    python -m iris.demo_multimodale citazioni   # four Citations of a value of a table: one supports it

The text of the files, the choice of the Reading and its reason are real. What the simulated model
transcribes is written here, and its tokens are estimated. The Workspace and the documents are real
too, in a temporary folder that is removed at the end. The answers cited and the pages they cite are
written here; the program says which Citation holds and which supports the value.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

from iris.gates.approval import ApprovalGate
from iris.harness.gateway import LLMProvider
from iris.harness.images import prepare
from iris.harness.multimodal import Readings, extract, media_ref
from iris.harness.pdf import Pdf
from iris.harness.tokens import estimate, image_tokens
from iris.harness.tool_turn import handle_calls
from iris.mock_backend.store import Store
from iris.rag.citations import Segment, check
from iris.rag.support import CellRef, missing
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.media import Cost, ExtractMode, ExtractResult
from iris.tools import build_registry, documents
from iris.workspace.workspace import Workspace, WorkspaceError

FILES = Path(__file__).parent / "demo_files"
_TABLE = (
    "| Area | Gennaio | Febbraio | Marzo |\n|---|---|---|---|\n"
    "| Nord | 120 | 135 | 150 |\n| Sud | 80 | 95 | 110 |"
)
_PAGES = {  # what the simulated model reads in each page
    "appunti.png": ("Chiamare Marta\nComprare il toner\nPrenotare la sala riunioni",),
    "tabella.pdf": (_TABLE,),
    "lineare.pdf": (),
    "scansione.pdf": ("La prima pagina", "La seconda pagina", "La terza pagina"),
    "figura.pdf": ("[A figure beside the text]",),
    "senza-bordi.pdf": (_TABLE,),
}
_DOCUMENT = (
    "# Riepilogo di marzo\n\n"
    "La spesa è salita a 215 € perché la sala riunioni è stata rinnovata.\n\n"
    "| Voce | Spesa |\n|---|---|\n| Toner | 80 € |\n| Sala | 135 € |\n"
)
_SHEET = (  # a page of a document, as the model that looks at it would transcribe it
    "Chilometri con una carica, per modalità di guida.\n\n"
    "| Modalità | VB-10 | VB-10 X |\n|---|---|---|\n"
    "| Eco | 130 km | 160 km |\n| Tour | 95 km | 115 km |"
)
_CELL = CellRef("scheda.pdf", "Tour", "VB-10 X", "115 km")
_CITED = (
    ("the row of the value, quoted whole", "«| Tour | 95 km | 115 km |» [scheda.pdf#p2]"),
    ("the row of another mode", "«| Eco | 130 km | 160 km |» [scheda.pdf#p2]"),
    ("the value alone", "«115 km» [scheda.pdf#p2]"),
    ("the same row in another document", "«| Tour | 95 km | 115 km |» [bozza.pdf#p2]"),
)
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class _Reader(LLMProvider):
    """Gives the pages of one file in order, with the tokens it would take, estimated."""

    def __init__(self, name: str) -> None:
        self._pages = iter(_PAGES[name])

    def complete(self, messages, tools=None) -> LLMResponse:
        text, (words, image) = next(self._pages), messages[1]["content"]
        picture = prepare(image["data"])
        asked = estimate(messages[0]["content"] + words["text"]) + image_tokens(picture.width, picture.height)
        return LLMResponse(text, [], Usage(asked, estimate(text)), "stop")


def _read(
    name: str,
    mode: ExtractMode = ExtractMode.AUTO,
    readings: Readings | None = None,
    ruled_tables: ExtractMode = ExtractMode.VISUAL,
) -> ExtractResult:
    ref = media_ref(FILES / name)
    return extract(
        ref, mode, provider=_Reader(name), model="simulated", readings=readings, ruled_tables=ruled_tables
    )


def _cost(cost: Cost) -> str:
    requests = "1 request" if cost.requests == 1 else f"{cost.requests} requests"
    return f"{requests}, {cost.input_tokens + cost.output_tokens} tokens{', all kept' if cost.kept else ''}"


def _readings() -> None:
    print("=== the same table, read in two ways")
    for mode in (ExtractMode.TEXT, ExtractMode.VISUAL):
        result = _read("tabella.pdf", mode)
        print(f"reading: {mode.value} ({_cost(result.cost_hint)})")
        print(result.content)
        print()
    print("=== the reading chosen for each file, why, and its cost (tokens estimated)")
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as folder:
        for ruled_tables, note in ((ExtractMode.VISUAL, " (the default)"), (ExtractMode.TEXT, "")):
            print(f"IRIS_RULED_TABLES={ruled_tables.value}{note}")
            readings = Readings(Path(folder) / ruled_tables.value)  # its own, so that each block shows its cost
            for name in _PAGES:
                result = _read(name, readings=readings, ruled_tables=ruled_tables)
                print(f"{name}: {result.mode_used.value}, {result.rule}; {_cost(result.cost_hint)}")
            print()
        print("=== a page is paid once: scansione.pdf")
        print(f"again: {_cost(_read('scansione.pdf', readings=readings).cost_hint)}")


def _paths() -> None:
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as folder:
        mine = Workspace.for_user("demo", root=Path(folder))
        other = Workspace.for_user("anna", root=Path(folder))
        other.create("segreto.pdf", b"of another Owner")
        mine.folder.mkdir(parents=True)
        # A name that says nothing: only where it leads does.
        (mine.folder / "appunti.pdf").symlink_to(other.folder / "segreto.pdf")
        print("=== five paths on a workspace; appunti.pdf is a link to a file of another owner")
        for path in ("riepilogo.pdf", "../fuori.pdf", "/etc/passwd", "../../anna/lavoro/segreto.pdf", "appunti.pdf"):
            try:
                mine.resolve(path)
            except WorkspaceError as error:
                print(f"{path}: refused, {error}")
            else:
                print(f"{path}: allowed")


def _docx_text(path: Path) -> str:
    """A line for each paragraph, those of the cells of a table included."""
    with zipfile.ZipFile(path) as file:
        body = ElementTree.fromstring(file.read("word/document.xml"))
    return "\n".join("".join(text.text or "" for text in line.iter(f"{_WORD}t")) for line in body.iter(f"{_WORD}p"))


def _refuse(question: str) -> bool:
    print(f"question:\n{question}\nsimulated answer: no")
    return False


def _documents() -> None:
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as folder:
        workspace = Workspace.for_user("demo", root=Path(folder))
        registry = build_registry(Store(), workspace=workspace)
        gate = ApprovalGate(registry, _refuse)
        print("=== crea_documento: a PDF, a DOCX, then the same name again, with a simulated no")
        pdf = workspace.folder / "riepilogo.pdf"
        # Another text for the last one: the file still holding the first shows that nothing was written.
        asked = ((_DOCUMENT, "pdf"), (_DOCUMENT, "docx"), (_DOCUMENT.replace("215 €", "300 €"), "pdf"))
        for number, (markdown, kind) in enumerate(asked, start=1):
            given = {"markdown": markdown, "formato": kind, "nome": "riepilogo"}
            call = ToolCall(f"call-{number}", documents.NAME, json.dumps(given))
            before = pdf.read_bytes() if pdf.exists() else None
            # As in a Turn: the errors shown are those the model gets. A new file asks nobody, a replacement does.
            (outcome,) = handle_calls([call], "tool_calls", registry, gate)
            if outcome.result.error is None:
                print(outcome.result.content)
                file = workspace.resolve(outcome.result.content)
            else:
                print(f"error: {outcome.result.error}")
                if kind != "pdf" or before is None:  # the call had no file to leave alone
                    print()
                    continue
                file = pdf
                if file.read_bytes() == before:
                    print(f"{file.name} is as it was, byte for byte:")
            print("\n".join(Pdf(file.read_bytes()).texts([1])) if file.suffix == ".pdf" else _docx_text(file))
            print()


def _citations() -> None:
    found = {f"{name}#p2": {Segment(name, None, _SHEET, 2, True)} for name in (_CELL.source_ref, "bozza.pdf")}
    print(
        f"=== four citations of one cell: row {_CELL.row}, column {_CELL.column} of {_CELL.source_ref}, "
        f"whose value is {_CELL.value}"
    )
    for title, answered in _CITED:
        (one,) = check(answered, found)
        why = missing(replace(one.citation, quoted=one.extract), _CELL)
        print()
        print(title)
        print(f"  {one.citation.source_ref}, page {one.page}: «{one.quoted}»")
        print("  extract:")
        print("\n".join(f"    {line}" for line in one.extract.split("\n")))
        print(f"  {'supports the value' if why is None else f'does not support it: {why}'}")


_DEMOS = {None: _readings, "cartella": _paths, "documenti": _documents, "citazioni": _citations}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris.demo_multimodale",
        description="The two Readings, the Workspace, the Created documents and the Citations of a table. No key needed.",
    )
    parser.add_argument("demo", nargs="?", choices=[name for name in _DEMOS if name], help="default: the Readings")
    _DEMOS[parser.parse_args(argv).demo]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
