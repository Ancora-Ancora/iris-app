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
_OURS = re.compile(r"[?&]utm_source=openai$")  # added by the service to each address
_LINK = re.compile(r"\[([^\[\]]*)\]\([^()]*\)")
_BULLET = re.compile(r"^\s*(?:[-*•#>]+|\d+[.)])\s+")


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
        except openai.OpenAIError as exc:
            raise WebSearchError(f"the web could not be searched: {type(exc).__name__}") from exc
        output = response.output or []
        searches = sum(i.type == "web_search_call" and i.action.type == "search" for i in output)
        used = response.usage
        return Found(
            _passages(output),
            Usage(used.input_tokens, used.output_tokens) if used else Usage(0, 0),
            FEE * searches,
            None if response.status == "completed" else "the web could not be searched: the search was cut short",
        )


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
                url = _OURS.sub("", url)
                titles.setdefault(url, visible_only(note.title or "").strip() or urlsplit(url).netloc)
                if text not in texts.setdefault(url, []):
                    texts[url].append(text)
    return tuple(Passage(titles[url], url, " ".join(found)) for url, found in texts.items())


def _statements(text: str, notes: list[Any]) -> list[tuple[Any, str]]:
    """Each citation with the statement before it; citations in a row share theirs."""
    found = []
    statement, end = "", 0
    for note in sorted((n for n in notes if n.type == "url_citation"), key=lambda n: n.start_index):
        between = _last_line(text[end : note.start_index])
        if between:
            statement = between
        elif not statement:  # the mark is on the statement itself
            statement = _last_line(_LINK.sub(r"\1", text[note.start_index : note.end_index]))
        found.append((note, statement))
        end = max(end, note.end_index)
    return found


def _last_line(text: str) -> str:
    """The last line with a word in it, without its bullet."""
    lines = [line for line in visible_only(text).splitlines() if re.search(r"\w", line)]
    return _BULLET.sub("", lines[-1]).strip(" ([") if lines else ""
