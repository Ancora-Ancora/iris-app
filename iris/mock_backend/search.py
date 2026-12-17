"""Simulated web search over four fictitious pages. No network, always the same results."""

import re

_PAGES = [
    {
        "title": "Risotto alla milanese: the classic recipe",
        "url": "https://example.com/ricette/risotto",
        "text": "Toast the rice, add saffron and broth a ladle at a time, finish with butter.",
        "keywords": "risotto riso ricetta ricette recipe rice saffron zafferano cucina",
    },
    {
        "title": "Milano-Roma train timetable",
        "url": "https://example.com/treni/milano-roma",
        "text": "Fast trains leave Milano Centrale for Roma Termini every thirty minutes.",
        "keywords": "treno treni orario orari milano roma train timetable schedule",
    },
    {
        "title": "City library opening hours",
        "url": "https://example.com/biblioteca/orari",
        "text": "The city library is open Monday to Saturday, from 9:00 to 19:00.",
        "keywords": "biblioteca orario orari apertura library opening hours libri",
    },
    {
        "title": "How to repot a plant",
        "url": "https://example.com/giardino/rinvasare",
        "text": "Pick a pot one size larger, loosen the roots and add fresh soil.",
        "keywords": "pianta piante rinvasare vaso terriccio plant repot pot soil giardino",
    },
]


def search(query: str) -> list[dict[str, str]]:
    """Pages matching the words (3+ letters) of the query, best first, as fresh dicts."""
    words = set(re.findall(r"\w{3,}", query.casefold()))
    scored = []
    for page in _PAGES:
        haystack = " ".join((page["title"], page["text"], page["keywords"])).casefold()
        score = sum(1 for w in words if w in haystack)
        if score:
            scored.append((score, page))
    scored.sort(key=lambda s: -s[0])  # stable: ties keep the declared order
    return [{k: p[k] for k in ("title", "url", "text")} for _, p in scored]
