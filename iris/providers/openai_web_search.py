"""The web searched by OpenAI, whatever the Provider of the model is."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any
from urllib.parse import urlsplit

import openai

from iris.config import DEFAULT_MODELS, Settings
from iris.real.pages import web_address
from iris.real.web_search import Found, Passage, WebSearchError
from iris.schemas.llm import Usage
from iris.schemas.text import visible_only

FEE = Decimal("0.01")  # dollars for one search, read on the vendor's page on 2026-12-23
_INSTRUCTIONS = (
    "Search the web and report only what the pages found say about the question, in the language of the "
    "question. Write short, complete statements, each followed by the citation of its page. When the "
    "pages do not tell it, say so."
)
_OURS = re.compile(r"([?&])utm_source=openai(&|(?=#)|$)")  # added by the service to each address
_LINK = re.compile(r"\[([^\[\]]*)\]\(.*\)")
_BULLET = re.compile(r"^\s*(?:[-*•#>]+|\d+[.)])\s+")

_JOIN = re.compile(r"[^\S\n]*(?:[,;/&|()*_][^\S\n]*)*(?:(?:e|ed|o|and|or)\b[ ()*_]*)?")  # what joins two marks, and says nothing
_GONE = "\0"  # where a mark that is only a reference was
_EMPTY = re.compile(r"\( ?\0 ?\)")
_BEFORE_A_STOP = re.compile(r" ?\0 ?(?=[.,;:!?)]|$)")

_UNREADABLE = (AttributeError, TypeError, ValueError)  # the SDK does not check the form of an answer


class OpenAIWebSearch:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.model = settings.model if settings.provider == "openai" else DEFAULT_MODELS["openai"]
        if client is None:
            client = openai.OpenAI(api_key=settings.embedding_key, max_retries=0, timeout=60)
        self._client = client

    def search(self, query: str) -> Found:
        try:
            response = self._client.responses.create(
                model=self.model,
                instructions=_INSTRUCTIONS,
                input=query,
                # Without a place of the person the service would take the United States.
                tools=[{"type": "web_search", "search_context_size": "low", "user_location": {"type": "approximate"}}],
                tool_choice="required",
                store=False,
            )
        except (openai.OpenAIError, *_UNREADABLE) as exc:
            raise WebSearchError(f"the web could not be searched: {type(exc).__name__}") from exc
        if not isinstance(getattr(response, "output", ()), (list, type(None))):  # not an answer of the service
            raise WebSearchError("the web could not be searched: the answer is not one of the service")
        output = response.output or []
        used = getattr(response, "usage", None)
        usage, fee = Usage(_count(used, "input_tokens"), _count(used, "output_tokens")), FEE * _searches(output)
        # From here on the search was paid: whatever is wrong with it, what it spent is told.
        if getattr(response, "status", None) != "completed":
            return Found((), usage, fee, "the web could not be searched: the search was cut short")
        try:
            return Found(_passages(output), usage, fee)
        except _UNREADABLE:
            return Found((), usage, fee, "the web could not be searched: the answer could not be read")


def _count(used: Any, name: str) -> int:
    value = getattr(used, name, None)
    return value if isinstance(value, int) else 0


def _searches(output: list[Any]) -> int:
    """The searches made, one that does not say what it did included."""
    calls = [item for item in output if getattr(item, "type", None) == "web_search_call"]
    return sum(getattr(getattr(call, "action", None), "type", "search") == "search" for call in calls)


def _passages(output: list[Any]) -> tuple[Passage, ...]:
    """The statements tied to an address, one Passage for each address; any other text is dropped."""
    titles: dict[str, str] = {}
    texts: dict[str, list[str]] = {}
    for item in output:
        for part in item.content if item.type == "message" else ():
            if part.type != "output_text":
                continue
            for note, text in _statements(part.text, part.annotations or []):
                url = web_address(note.url)
                if url is None or not text:
                    continue
                url = _OURS.sub(lambda tag: tag[1] if tag[2] else "", url)
                titles.setdefault(url, visible_only(note.title or "").strip() or urlsplit(url).netloc)
                if text not in texts.setdefault(url, []):
                    texts[url].append(text)
    return tuple(Passage(titles[url], url, " ".join(found)) for url, found in texts.items())


def _statements(text: str, notes: list[Any]) -> list[tuple[Any, str]]:
    """Each citation with the text of its whole line; one alone on a line has the line above.

    A sentence does not tell which of its words belong to which citation: a line is never divided.
    """
    placed = sorted(
        (n for n in notes if n.type == "url_citation" and isinstance(n.start_index, int) and isinstance(n.end_index, int)),
        key=lambda n: n.start_index,
    )  # fmt: skip
    told, at = "", 0  # the text so far, with the words of each link and _GONE for any other mark
    rows: list[int] = []  # the line of each citation
    for note in placed:
        if note.start_index >= at:  # else the same mark again, for another page
            between = text[at : note.start_index]
            joins = told.endswith(_GONE) and _JOIN.fullmatch(between) and between.count("(") == between.count(")")
            alone = (told if joins else told + between).rstrip(f" {_GONE}").endswith("(")  # in parentheses of its own
            label = None if alone else _label(text[note.start_index : note.end_index])
            told += "" if joins and label is None else between
            rows.append((rows[-1] if rows else 0) + between.count("\n"))
            told += _GONE if label is None else " ".join(label.split())
            at = max(note.start_index, note.end_index)
        else:
            rows.append(rows[-1] if rows else 0)
    lines: list[str] = []
    for line in (told + text[at:]).split("\n"):
        words = _plain(line)
        lines.append(words if _has_words(words) else lines[-1] if lines else "")
    return [(note, lines[row]) for note, row in zip(placed, rows)]


def _label(mark: str) -> str | None:
    """The words of a mark that is a link or plain text; None for one that is only a reference."""
    link = _LINK.fullmatch(mark)
    if link:
        return link[1]
    return None if mark[:1] in ("(", "[", "【", "") else mark


def _has_words(text: str) -> bool:
    return re.search(r"\w", visible_only(text)) is not None


def _plain(line: str) -> str:
    """The line without its bullet and without the places of the marks taken away."""
    line = " ".join(_BULLET.sub("", line).split())
    line = _EMPTY.sub(_GONE, re.sub(r"\0[ \0]*", f"{_GONE} ", line))
    return " ".join(visible_only(_BEFORE_A_STOP.sub("", line).replace(_GONE, " ")).split()).lstrip(":,; ")
