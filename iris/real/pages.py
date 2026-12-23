"""The pages of the web that the real searches of a Run found, for whoever shows its answer."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from iris.harness.problems import one_line
from iris.schemas.run import Turn
from iris.schemas.text import visible_only
from iris.tools.search_web import SPEC


@dataclass(frozen=True)
class WebPage:
    title: str
    url: str

    @property
    def site(self) -> str:
        return urlsplit(self.url).hostname or ""


def web_address(url: Any) -> str | None:
    """The address, when it is one of the web: only that may become a link."""
    if not isinstance(url, str) or visible_only(url) != url or re.search(r"[\s\\]", url):
        return None
    try:
        parts = urlsplit(url)
        return url if parts.scheme in ("http", "https") and parts.hostname else None
    except ValueError:
        return None


def web_pages(turns: Iterable[Turn]) -> list[WebPage]:
    """Each page once, in the order found; those of the simulated search are not of the web."""
    pages: dict[str, WebPage] = {}
    for turn in turns:
        for call, result in zip(turn.proposed_calls, turn.results):
            if call.name == SPEC.name and result.error is None:
                for page in _given(result.content):
                    pages.setdefault(page.url, page)
    return list(pages.values())


def page_lines(turns: Iterable[Turn]) -> list[str]:
    """The same for the terminal, one a line."""
    return [one_line(f"[web: {page.title}: {page.url}]") for page in web_pages(turns)]


def _given(content: str) -> Iterator[WebPage]:
    try:
        data = json.loads(content)
        if data["simulated"] is not False:
            return
        for item in data["results"]:
            if url := web_address(item["url"]):
                yield WebPage(visible_only(str(item["title"])).strip() or url, url)
    except (ValueError, TypeError, KeyError):
        return
