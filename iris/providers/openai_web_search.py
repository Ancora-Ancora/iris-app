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

_JOIN = re.compile(r"[\s,;/&|()*_]*(?:(?:e|ed|o|and|or)\b[\s()*_]*)?")  # what joins two marks, and says nothing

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
    """Each citation with the text beside it on its line; one alone on a line has the line above."""
    placed = sorted(
        (n for n in notes if n.type == "url_citation" and isinstance(n.start_index, int) and isinstance(n.end_index, int)),
        key=lambda n: n.start_index,
    )  # fmt: skip
    found: list[tuple[Any, str]] = []
    line, statement, end, opened = -1, "", 0, False
    for position, note in enumerate(placed):
        if position < len(found):  # read with the ones before it
            continue
        start = text.rfind("\n", 0, note.start_index) + 1
        stop = text.find("\n", note.start_index)
        stop = len(text) if stop < 0 else stop
        if start != line:
            above = "" if line >= 0 and not _has_words(text[end:start]) else _last_line(text[:start])
            line, statement, end = start, above or statement, start
            first = True
        else:
            first = False
        if note.start_index < end and not first:  # the same mark again, for another page
            found.append((note, statement))
            continue
        following = placed[position + 1].start_index if position + 1 < len(placed) else stop
        before = _BULLET.sub("", text[end : note.start_index]) if first else text[end : note.start_index]
        after = text[note.end_index : max(note.end_index, min(following, stop))]
        group = _group(text, placed[position:])
        lead = "" if opened and not first else before
        if len(group) > 1 and (shared := _shared(text, lead, group, placed[position + len(group) :], stop)):
            statement, end, opened = shared, max(n.end_index for n in group), opened and not first
            found += [(n, statement) for n in group]
            continue
        label = _label(text[note.start_index : note.end_index])
        bracketed = before.count("(") > before.count(")") or label is None
        if first:
            opened = not bracketed and not _has_words(before)
        if opened and not bracketed:  # `[title](address): text`
            statement = _plain((before if first else "") + label + after)
        elif first and following >= stop and not bracketed and _goes_on(before, after):  # a link inside a sentence
            statement = _plain(before + label + after)
        elif _says(before):  # `text (address)`
            statement = _plain(before)
        elif first and _says(after):  # `[1] text`
            statement = _plain(after)
        found.append((note, statement))
        end = max(end, note.end_index)
    return found


def _group(text: str, notes: list[Any]) -> list[Any]:
    """The first citation and those named with it: `[a] e [b]`."""
    group = notes[:1]
    for note in notes[1:]:
        between = text[group[-1].end_index : note.start_index]
        if "\n" in between or not _JOIN.fullmatch(between):
            break
        group.append(note)
    return group


def _shared(text: str, lead: str, group: list[Any], others: list[Any], stop: int) -> str | None:
    """The text that follows citations named together, with what leads to them; None when it is not of them all."""
    end = max(note.end_index for note in group)
    alone = not others or others[0].start_index >= stop
    after = text[end : stop if alone else others[0].start_index]
    told = after.lstrip(" )]*_")
    labels = [_label(text[note.start_index : note.end_index]) for note in group]
    marks = None in labels or lead.count("(") > lead.count(")")
    if not _has_words(told):
        return None
    if not told.startswith(":"):  # `Secondo [a] e [b] text`, or `[1][2] text`
        if not _goes_on(lead, after) or (_has_words(lead) and (marks or not alone)):
            return None
    if marks:
        return _plain(lead.rstrip(" (") + (told if _has_words(lead) and told[0] == ":" else " " + told.lstrip(" :")))
    names, at = "", group[0].start_index
    for note, label in zip(group, labels):
        if note.start_index >= at:  # else the same mark again, for another page
            names += text[at : note.start_index] + label
            at = note.end_index
    return _plain(lead + names + after)


def _label(mark: str) -> str | None:
    """The words of a mark that is a link or plain text; None for one that is only a reference."""
    link = _LINK.fullmatch(mark)
    if link:
        return link[1]
    return None if mark[:1] in ("(", "[", "【", "") else mark


def _goes_on(before: str, after: str) -> bool:
    """Whether a sentence begun before a mark goes on after it."""
    return not before.rstrip().endswith((".", "!", "?")) and _has_words(after) and after.lstrip()[0] not in ".;!?,)"


def _has_words(text: str) -> bool:
    return re.search(r"\w", visible_only(text)) is not None


def _says(text: str) -> bool:
    """Whether it has words that do more than join two marks."""
    return _has_words(text) and not _JOIN.fullmatch(text)


def _plain(text: str) -> str:
    return " ".join(visible_only(text).split()).strip(" ([")


def _last_line(text: str) -> str:
    """The last line with a word in it, without its bullet."""
    lines = [line for line in text.splitlines() if _has_words(line)]
    return _plain(_BULLET.sub("", lines[-1])) if lines else ""
