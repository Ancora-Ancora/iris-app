"""The Citations of an answer, checked against the Segments its Conversation found.

An answer cites as «words of the document» [name.md#3], or [name.pdf#p2] for a page it read; other
ways to write it are read too, as «words» [name.pdf, pagina 2] and one that names only the
document, «words» [name.md]. Only the program says that a Citation holds.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date

from iris.harness.problems import one_line
from iris.rag.tables import headings, tables
from iris.schemas.knowledge import Citation
from iris.schemas.run import AgentRun

TOOL = "search_docs"
READER = "read_document"
_SUFFIX = "md|txt|pdf|png|jpe?g|webp"  # of what can be cited
UNDATED = "data non indicata"
# An identifier with no brackets around it; one with "://" is a web address.
_LOOSE = r"""(?<![^\s«»“”"()\[\]【】`*—–])[^\s«»“”"()\[\]【】`*—–]{1,200}\.(?:SUFFIX)#p?\d+(?:[-–]#?p?\d+)?""".replace("SUFFIX", _SUFFIX)
# The words, then what may stand between them and the identifier, in brackets of any shape or in none.
_QUOTED = re.compile(
    r'(?:«((?:[^«»]|«[^«»]*»)+)»|“([^“”]+)”|"([^"\n]+)")[\s.,;:*_`—–-]*'
    rf'(?=[\[(【]|[^«»“”"()\[\]【】\n]{{1,200}}\.(?:{_SUFFIX})#p?\d)',
    re.I,
)
_WORDS = re.compile(r'(?:«((?:[^«»]|«[^«»]*»)+)»|“([^“”]+)”|"([^"\n]+)")')
_SAME_SENTENCE = re.compile(r"(?:[^«»“”\"\[\]【】\n.!?;]|[.!?;](?!\s+[A-ZÀ-Þ]))*")
_FAR = 300  # characters between words and an identifier: beyond, they are not of one citation
_BRACKETS = re.compile(
    r"\[([^\[\]\n]{1,500}#p?\d[^\[\]\n]{0,500})\]|\(([^()\[\]\n]{1,500}#p?\d[^()\[\]\n]{0,500})\)|【([^【】\n]{1,500}#p?\d[^【】\n]{0,500})】"
)
_BARE = re.compile(
    rf"\[[^\[\]\n]{{1,500}}\.(?:{_SUFFIX})#p?\d[^\[\]\n]{{0,500}}\]|\([^()\[\]\n]{{1,500}}\.(?:{_SUFFIX})#p?\d[^()\[\]\n]{{0,500}}\)"
    rf"|【[^【】\n]{{1,500}}\.(?:{_SUFFIX})#p?\d[^【】\n]{{0,500}}】|({_LOOSE})",
    re.I,
)
_ALONE = re.compile(_LOOSE, re.I)
_LISTS = re.compile(r"\[([^\[\]\n]{1,500})\]|\(([^()\[\]\n]{1,500})\)|【([^【】\n]{1,500})】")
_LEAD = r"(?:(?:(?:fonte|source)\s*:|(?:vedi|cfr\.)(?=\s))\s*)?"  # what may come before the name of a document
_OPENS, _LEADS = re.compile(rf"[\[(【]\s*{_LEAD}`?", re.I), re.compile(_LEAD, re.I)
_CLOSES = re.compile(r"`?\s*[\])】]")
_AND = re.compile(r"\s*[,;]\s*|\s+e\s+")
_PAGE = r"(?!\d{4}-\d)\d{1,9}(?!\w|\.\w)"  # not the year of a date
_IN_WORDS = re.compile(  # `, pagina 2`, `, pp. 1-3`, `, pagine 1 e 2`; the day of a date that follows is not a page
    rf"(?: ?[,;] ?| )(?:a\s+)?(?:pagin[ae]|pages?|pagg?\.?|pp?\.?)\s*({_PAGE}(?:(?:\s*[-–,]\s*|\s+e\s+){_PAGE}(?!\s+[^\W\d_]{{2}}))*)", re.I
)
_LISTED = r"#?p?\d+(?:\s*[-–]\s*#?p?\d+)?"
# What follows the name of a source: `#p3`, `#1, 2` in brackets, `, pagina 2`, and the date that the page of IRIS shows.
_PLACES = (
    rf"(?:(?=#){_LISTED}(?:(?:(?:\s*[,;]\s*|\s+e\s+){_LISTED})+(?=\s*`?[\])】]))?)?"
    rf"(?:{_IN_WORDS.pattern})?(?:\s*[,;]\s*\d{{4}}-\d{{2}}-\d{{2}}(?!\d))?"
)
_ANY_NAME = rf"""(?:(?<=[\[(【])[^\[\]()【】\n,;]{{1,300}}?|[^\s«»“”"()\[\]【】`*,;]{{1,200}})\.(?:{_SUFFIX})(?!\w)"""
_EMPTIED = re.compile(rf"[\[(【][\s`,;]*{_LEAD}[\s`,;]*[\])】]", re.I)  # brackets that held only names
_FIRST_LAST = re.compile(r"(\d+)(?:\s*[-–]\s*(\d+))?")
_LINK = re.compile(r"\([^()\s]*://")  # after a bracket: it was the text of a link
_NAMED = re.compile(r"(.*)#(p?)(\d+)(?:\s*[-–]\s*#?p?(\d+))?")  # `#3` is a Segment, `#p3` a page
_DOCUMENT = re.compile(rf"\.(?:{_SUFFIX})$", re.I)
_NUMBER = re.compile(r"p?\d+")
_MARKS = str.maketrans(
    {"“": '"', "”": '"', "«": '"', "»": '"', "’": "'", "‘": "'", "`": None, "\u00ad": None, "\u2060": None, "\u2212": "-"}
)
_CUT = re.compile(r"(?<=\w)[-\u00ad\u2010][ \t]*\r?\n[ \t]*(?=\w)")  # a hyphen at the end of a line, inside a word or a compound
_JOINT = "-\0"  # what stands for it when the words are compared
_SIGN_IN_CELL = re.compile(r"\|(?=[*_`]*[-+\u2212])")
# One number with its thousands apart, as 1 150 or 1'150: neither 2024 150, nor VB-10 150, nor 3 150.000.
_THOUSANDS = re.compile(r"(?<![\w.,])(?<![^\W\d_]-)\d{1,3}(?:[ \u00a0\u2009\u202f'\u2019]\d{3})+(?!\d|[.,]\d{3}(?!\d))")
_EMPHASIS = re.compile(r"(?<![^\W_])[*_]+|[*_]+(?![^\W_])")  # around words, not inside a name or a sum


@dataclass(frozen=True)
class Segment:
    """What a search gave of a Segment, or the Tool that reads of a page, read again from the Run."""

    source_ref: str
    date: date | None
    text: str
    page: int | None = None
    seen: bool = False  # transcribed from an image


@dataclass(frozen=True)
class Checked:
    """A Citation as written; `citation` is None when it does not hold."""

    quoted: str
    citation: Citation | None = None
    date: date | None = None
    page: int | None = None
    seen: bool = False
    extract: str = ""  # the words on their lines in the Segment, after the headings of their table when they lack them
    headings: tuple[str, ...] = ()  # the headings added to the extract, to show them


Found = dict[str, set[Segment]]  # by identifier: a document indexed again may have given two texts
Documents = dict[str, list[str]]  # by document: the identifiers of its Segments found


def found_segments(runs: Iterable[AgentRun]) -> Found:
    """The Segments the searches of these Runs gave to the model, and the pages it read."""
    found: Found = {}
    for run in runs:
        for turn in run.turns:
            for call, result in zip(turn.proposed_calls, turn.results):
                given = _GIVEN.get(call.name)
                if given is not None and result.error is None:
                    for name, segment in given(result.content):
                        found.setdefault(name, set()).add(segment)
    return found


def _day(written: str) -> date | None:
    return None if written == UNDATED else date.fromisoformat(written)


def _given(content: str) -> Iterator[tuple[str, Segment]]:
    try:
        for item in json.loads(content)["segments"]:
            yield item["id"], Segment(item["source"], _day(item["date"]), item["text"], item.get("page"), item.get("seen", False))
    except (ValueError, TypeError, KeyError, AttributeError):
        return


def _pages(content: str) -> Iterator[tuple[str, Segment]]:
    try:
        read = json.loads(content)
        source, day = read["source"], _day(read.get("date", UNDATED))  # a Run of before has none
        for item in read["pages"]:
            page = item["page"] if source.lower().endswith(".pdf") else None  # any other file has only one
            yield item["id"], Segment(source, day, item["text"], page, item.get("seen", False))
    except (ValueError, TypeError, KeyError, AttributeError):
        return


_GIVEN = {TOOL: _given, READER: _pages}


def check(answer: str, found: Found) -> list[Checked]:
    """Every Citation in the answer, in order, each once.

    One holds when its Segment was found and its words are there, whole; spaces, the shape of
    quotation marks, the marks of bold, italics and code and a hyphen that cuts a word at the end
    of a line do not count. One that names only the document holds when its words are in a Segment
    of it that was found: the first is the one cited.
    """
    documents = _documents(found)
    checked: dict[Checked, int] = {}
    taken = []
    at = 0
    while match := _QUOTED.search(answer, at):
        at = match.start() + 1  # a citation may be inside these words
        names, end = _names(answer, match.end(), found, documents)
        if not names:
            continue
        one = _checked(match, names, found)
        if one.citation or not _QUOTED.search(answer, at, match.end(match.lastindex)):
            at = match.end()  # inside words that hold, a citation is text of the document
        taken.append((match.start(), end))
        checked.setdefault(one, match.start())
    words = {m.end(): m for m in _WORDS.finditer(answer) if not any(start <= m.start() < end for start, end in taken)}
    for match in _BARE.finditer(answer):
        if any(start <= match.start() < end for start, end in taken) or (match[1] and "://" in match[1]):
            continue
        name = _whole(answer, match, found) if match[1] else match[0]
        if match[1] and (said := _said(answer, match.end() - len(name), words)):
            checked.setdefault(_checked(said, [name, *_listed(name)], found), said.start())
        else:  # it names a Segment, but no words to look for
            checked.setdefault(Checked(name), match.start())
    return sorted(checked, key=checked.__getitem__)


def _checked(words: re.Match[str], names: list[str], found: Found) -> Checked:
    quoted = " ".join((words[1] or words[2] or words[3]).split())
    for name in names:
        if holding := [one for segment in found.get(name, ()) if (one := _held(quoted, name, segment))]:
            # Of more texts the one that gives the headings, then the newest: never by the order of the set.
            return max(holding, key=lambda one: (bool(one.headings), one.date or date.min, repr(one)))
    return Checked(quoted)


def _held(quoted: str, name: str, segment: Segment) -> Checked | None:
    """The Citation of these words when they are in the Segment."""
    place = _find(quoted, segment.text)
    if place is None:
        return None
    words, line = place
    added = _headings(segment.text, line)
    extract = "\n".join([*map(_plain, added), words])
    columns = headings(_EMPHASIS.sub("", added[0])) if added else ()
    citation = Citation(name, segment.source_ref, quoted)
    return Checked(quoted, citation, segment.date, segment.page, segment.seen, extract, columns)


def _whole(answer: str, match: re.Match[str], found: Found) -> str:
    """The identifier without brackets that ends there; the name of a document found may hold spaces."""
    known = [n for n in found if n.endswith(match[1]) and answer.endswith(n, 0, match.end())]
    return max(known, key=len, default=match[1])


def _said(answer: str, at: int, words: dict[int, re.Match[str]]) -> re.Match[str] | None:
    """The words quoted before the identifier that begins there, in its sentence; each only once."""
    end = max(answer.rfind(mark, max(0, at - _FAR), at) for mark in "»”\"") + 1
    return words.pop(end, None) if end and _SAME_SENTENCE.fullmatch(answer, end, at) else None


def _documents(found: Found) -> Documents:
    """The identifiers of each document found, in the order of its text; the longest names first."""
    documents: Documents = {}
    for name in sorted(found, key=lambda name: (len(name.rpartition("#")[2]), name)):
        for source in {segment.source_ref for segment in found[name]}:
            documents.setdefault(source, []).append(name)
    return dict(sorted(documents.items(), key=lambda one: -len(one[0])))


def _names(answer: str, at: int, found: Found, documents: Documents) -> tuple[list[str], int]:
    """The identifiers in the brackets that begin here, or the one without, and where they end."""
    names: list[str] = []
    if not answer.startswith(("[", "(", "【"), at):
        if (alone := _ALONE.match(answer, at)) and "://" not in alone[0]:
            return list(_listed(alone[0])), alone.end()
        known = [n for n in found if answer.startswith(n, at) and not answer[at + len(n) : at + len(n) + 1].isdecimal()]
        return known[:1], at + len(known[0]) if known else at
    if answer.startswith("([", at):
        at += 1
    while answer.startswith(("[", "(", "【"), at):
        known = next((n for n in found if answer.startswith(f"[{n}]", at)), None)  # a name may hold any character
        if known is not None:
            names.append(known)
            at += len(known) + 2
        elif match := _BRACKETS.match(answer, at):
            inside = match[1] or match[2] or match[3]
            names += [*_listed(inside), *_of_documents(inside, documents, mixed=True)]
            at = match.end()
        else:
            given, end = _only_documents(answer, at, found, documents)
            if not given or _LINK.match(answer, end):
                break
            names += given
            at = end
    return names, at


def _only_documents(answer: str, at: int, found: Found, documents: Documents) -> tuple[list[str], int]:
    """The identifiers for the brackets that begin here and hold only names of documents, or pages of them in words, and where they end.

    Any text that ends as a document does counts as the name of one.
    """
    start = _OPENS.match(answer, at).end()
    for source, names in documents.items():  # a name may hold any character
        if answer.startswith(source, start) and (close := _CLOSES.match(answer, start + len(source))):
            return names, close.end()
    if match := _LISTS.match(answer, at):
        inside = match[1] or match[2] or match[3]
        return _of_pages(inside, found, documents) or _of_documents(inside, documents), match.end()
    return [], at


def _of_pages(inside: str, found: Found, documents: Documents) -> list[str]:
    """The identifiers for `a.pdf, pagina 2` and the like; none when no page is told of a document.

    What else follows, as the date in the title that the page of IRIS gives to a source, does not count.
    """
    inside = " ".join(inside.split())
    names: list[str] = []
    source, at = None, 0
    for match in _IN_WORDS.finditer(inside):
        before = re.sub(r"^[\s,;]*(?:e(?:\s+|$))?", "", inside[at : match.start()])
        if listed := _sources(before, documents):
            *whole, source = listed
            names += [name for one in whole for name in documents.get(one, [one])]
        elif before or source is None:
            return []
        for pages in _FIRST_LAST.finditer(match[1]):
            first, last = int(pages[1]), int(pages[2] or pages[1])
            for page in range(first, min(last, first + 20) + 1):
                names += _on_page(source, page, found, documents)
        at = match.end()
    return names + _of_documents(inside[at:], documents, mixed=True) if names else []


def _on_page(source: str, page: int, found: Found, documents: Documents) -> list[str]:
    """The identifiers of what was found on that page; a file that is not a PDF is all on page 1."""
    there = [n for n in documents.get(source, ()) if any(s.source_ref == source and (s.page or 1) == page for s in found[n])]
    return there or [f"{source}#p{page}"]


def _of_documents(inside: str, documents: Documents, mixed: bool = False) -> list[str]:
    """The identifiers of the documents listed; one never found gives its name, which no Segment has."""
    return [name for one in _sources(inside, documents, mixed) for name in documents.get(one, [one])]


def _sources(inside: str, documents: Documents, mixed: bool = False) -> list[str]:
    """The names of the documents listed; none when something else is there too, unless `mixed`."""
    inside = " ".join(inside.replace("`", "").split())
    if not inside.startswith(tuple(documents)):
        inside = inside[_LEADS.match(inside).end() :]
    rest = inside
    parts = []
    while rest:
        known = next((d for d in documents if rest == d or (rest.startswith(d) and _AND.match(rest, len(d)))), None)
        cut = _AND.search(rest)
        end = len(known) if known else cut.start() if cut else len(rest)
        parts.append(rest[:end])
        rest = rest[cut.end() :] if (cut := _AND.match(rest, end)) else ""
    listed = [part for part in parts if part in documents or _is_document(part)]
    if len(listed) < len(parts) and not mixed:
        listed = [inside] if _is_document(inside) else []  # a name with a comma or an «e» in it
    return listed


def _is_document(name: str) -> bool:
    return _DOCUMENT.search(name) is not None and "://" not in name


def _listed(inside: str) -> Iterator[str]:
    """`a.md#1, 2`, `a.md#1-2` and the like, one by one."""
    inside = inside.replace("`", "").strip()
    yield inside
    source = ""
    for part in re.split(r"\s*[,;]\s*|\s+e\s+", inside):
        if match := _NAMED.fullmatch(part):
            source = match[1] or source
            page = match[2]
            first, last = int(match[3][:9]), int((match[4] or match[3])[:9])
            for position in range(first, min(last, first + 20) + 1):
                yield f"{source}#{page}{position}"
        elif source and _NUMBER.fullmatch(part):
            yield f"{source}#{page}{part.removeprefix('p')}"


def without_sources(answer: str, found: Found) -> str:
    """The answer without what names a source, in brackets or not: a year or a number in it is not said by the answer."""
    documents = "|".join(map(re.escape, _documents(found)))  # they may hold any character
    ends_found = re.compile(rf"(?<![\w./-])(?:{documents})\Z", re.I) if documents else None

    def words_before(match: re.Match[str]) -> str:
        """In brackets words may come before a name: when it is of a document found, they are of the answer."""
        known = ends_found and ends_found.search(match["name"])
        return f"{match['name'][: known.start()]} " if known else " "

    names = f"{documents}|{_ANY_NAME}" if documents else _ANY_NAME
    return _EMPTIED.sub(" ", re.sub(rf"(?P<name>{names}){_PLACES}", words_before, answer, flags=re.I))


def contains(words: str, text: str) -> bool:
    """Whether the words are in the text as those of a Citation must be, in capitals or not.

    More than for a Citation, a number is whole also with a sign right after the bar of its cell, or with
    its thousands apart: neither `|-150|` nor `1 150` holds `150`.
    """
    return _find(_joined(words), _joined(_SIGN_IN_CELL.sub("| ", text)), re.I) is not None


def _joined(text: str) -> str:
    """The text with each number that has its thousands apart as one word."""
    return _THOUSANDS.sub(lambda number: re.sub(r"\D", "_", number[0]), text)


def _find(quoted: str, text: str, flags: int = 0) -> tuple[str, int] | None:
    """The words on the lines they have in the text, and the number of the line where they begin; None when they are not there."""
    wanted = _plain(quoted)
    if not re.search(r"\w", wanted):
        return None
    there, numbers = _plain_lines(text)
    # Whole words, and whole numbers: neither «500» of 1.500, nor «5» of -5.
    before = r"(?<!\w)(?<!\d[.,])(?<!^[-+])(?<!\s[-+])" if wanted[0].isdigit() else r"(?<!\w)"
    after = r"(?!\w)(?![.,]\d)" if wanted[-1].isdigit() else r"(?!\w)"
    words = _however_cut(wanted) if _JOINT in there else re.escape(wanted)
    # A line end counts as a space, and takes one place as it does: what is found is at the same place in both.
    match = re.search(before + words + after, there.replace("\n", " "), flags)
    if match is None:
        return None
    start = match.start()
    line = numbers[there.count("\n", 0, start)] + there.count("\0", there.rfind("\n", 0, start) + 1, start)
    return _on_lines(wanted, there[start : match.end()]), line


def _plain_lines(text: str) -> tuple[str, list[int]]:
    """The text made plain, without its empty lines, and the number in the text of each line left.

    Lines joined by a word cut in two are one, with a `_JOINT` for each line end.
    """
    lines, numbers = [], []
    number = 0
    for line in _CUT.sub(_JOINT, text.replace("\0", "")).split("\n"):
        if plain := _plain(line):
            lines.append(plain)
            numbers.append(number)
        number += 1 + line.count("\0")
    return "\n".join(lines), numbers


def _on_lines(wanted: str, there: str) -> str:
    """The words as they were quoted, with a line end for each space that is one in the text."""
    signs = []
    at = 0
    for sign in wanted:
        if sign == " ":
            signs.append(" " if there[at] == " " else "\n")
        else:  # a hyphen at the end of a line that was not quoted, or the line end after one that was
            if sign != "-" and there.startswith(_JOINT, at):
                at += len(_JOINT)
            elif there[at] == "\0" != sign:
                at += 1
            signs.append(sign)
        at += 1
    return "".join(signs)


def _headings(text: str, line: int) -> list[str]:
    """The lines of the headings of the table that has this line, as far as they come before it."""
    start = sum(len(one) + 1 for one in text.split("\n")[:line])
    for table in tables(text):
        if table.start < start < table.end:
            return text[table.start : min(start, table.rows)].removesuffix("\n").split("\n")
    return []


def _however_cut(wanted: str) -> str:
    """The pattern of these words in a text with hyphens at the end of a line.

    Such a hyphen may only cut a word («do-/mande») or be its own («socio-/economico»): nothing says which,
    so both hold. It never joins two numbers, nor a small letter to a capital («Emilia-/Romagna»).
    """
    pattern = []
    for at, sign in enumerate(wanted):
        before = wanted[at - 1 : at]
        if sign == " " and before == "-":
            pattern.append("[ \0]")
        elif before == "-":
            pattern.append("\0?" + re.escape(sign))
        elif before.isalpha() and sign.isalpha() and (sign.islower() or before.isupper()):
            pattern.append(f"(?:{_JOINT})?" + re.escape(sign))
        else:
            pattern.append(re.escape(sign))
    return "".join(pattern)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_MARKS)
    return " ".join(_EMPHASIS.sub("", text).split())


def source_lines(answer: str, runs: Iterable[AgentRun]) -> list[str]:
    """The Citations of an answer for the terminal, one a line."""
    lines = []
    for one in check(answer, found_segments(runs)):
        if one.citation is None:
            lines.append(one_line(f"[citation not verified: {one.quoted}]"))
        else:
            origin = [one.citation.source_ref]
            if one.page is not None:
                origin.append(f"page {one.page}")
            origin.append(one.date.isoformat() if one.date else "no date")
            if one.seen:
                origin.append("read from an image")
            columns = f", columns: {', '.join(one.headings)}" if one.headings else ""
            lines.append(one_line(f"[source: {', '.join(origin)}: «{one.quoted}»{columns}]"))
    return lines
