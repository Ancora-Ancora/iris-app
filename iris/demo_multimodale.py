"""Demo of the two Readings of a document: no key, no network, a simulated model.

    python -m iris.demo_multimodale

The text of the files, the choice of the Reading and its reason are real. What the simulated model
transcribes is written here, and its tokens are estimated.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from iris.harness.gateway import LLMProvider
from iris.harness.images import prepare
from iris.harness.multimodal import Readings, extract, media_ref
from iris.harness.tokens import estimate, image_tokens
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.media import Cost, ExtractMode, ExtractResult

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


class _Reader(LLMProvider):
    """Gives the pages of one file in order, with the tokens it would take, estimated."""

    def __init__(self, name: str) -> None:
        self._pages = iter(_PAGES[name])

    def complete(self, messages, tools=None) -> LLMResponse:
        text, (words, image) = next(self._pages), messages[1]["content"]
        picture = prepare(image["data"])
        asked = estimate(messages[0]["content"] + words["text"]) + image_tokens(picture.width, picture.height)
        return LLMResponse(text, [], Usage(asked, estimate(text)), "stop")


def _read(name: str, mode: ExtractMode = ExtractMode.AUTO, readings: Readings | None = None) -> ExtractResult:
    return extract(media_ref(FILES / name), mode, provider=_Reader(name), model="simulated", readings=readings)


def _cost(cost: Cost) -> str:
    requests = "1 request" if cost.requests == 1 else f"{cost.requests} requests"
    return f"{requests}, {cost.input_tokens + cost.output_tokens} tokens{', all kept' if cost.kept else ''}"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="iris.demo_multimodale", description="The two Readings of a document. No key needed."
    ).parse_args(argv)
    print("=== the same table, read in two ways")
    for mode in (ExtractMode.TEXT, ExtractMode.VISUAL):
        result = _read("tabella.pdf", mode)
        print(f"reading: {mode.value} ({_cost(result.cost_hint)})")
        print(result.content)
        print()
    print("=== the reading chosen for each file, why, and its cost (tokens estimated)")
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as folder:
        readings = Readings(Path(folder) / "readings")
        for name in _PAGES:
            result = _read(name, readings=readings)
            print(f"{name}: {result.mode_used.value}, {result.rule}; {_cost(result.cost_hint)}")
        print()
        print("=== a page is paid once: scansione.pdf")
        print(f"again: {_cost(_read('scansione.pdf', readings=readings).cost_hint)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
