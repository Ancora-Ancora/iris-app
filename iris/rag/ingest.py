"""Documents become Segments in the index.

    python -m iris.rag.ingest            the whole folder of the documents
    python -m iris.rag.ingest FILE ...   these only
    python -m iris.rag.ingest --anew     every document again, in an index made from nothing

A PDF whose text is not enough, and an image, are shown to the model a page at a time: see
`docs/reading.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date
from itertools import takewhile
from pathlib import Path

from iris.config import ConfigError, Settings, load_settings
from iris.harness.gateway import LLMProvider, ProviderError, create_provider
from iris.harness.multimodal import (
    BLANK_PAGE,
    INSTRUCTION_VERSION,
    Choice,
    Readings,
    UnreadableDocument,
    choose,
    extract,
    media_ref,
)
from iris.harness.pdf_tables import TABLES_VERSION
from iris.harness.problems import one_line
from iris.rag.embeddings import EmbeddingError, Embeddings, embedding_name, embeddings_from_config
from iris.rag.index import DocumentIndex, IndexUnusable, writer
from iris.rag.tables import Table, tables
from iris.schemas.knowledge import Chunk, ChunkPolicy, IngestReport, day
from iris.schemas.media import PDF_TYPE, ExtractMode
from iris.schemas.text import invisible, is_blank, visible_only
from iris.workspace.workspace import in_a_workspace

# Of every indexing of IRIS, chosen in docs/chunking.md; another makes the next one cut all again.
CHUNKING = ChunkPolicy(1200, 100, "table")
SUFFIXES = (".md", ".txt")
MEDIA_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
MOST_PAGES = 50  # shown to the model by one command, unless told otherwise
_LARGEST = 5_000_000  # bytes of a text
_KEY = re.compile(r"""["']?([\w.][\w .-]*?)["']?[ \t]*:(?:\s+(.*))?$""")  # a line `name: value` of a header
_CLOSE = re.compile(r"""["']?(date|data|title)["']?[ \t]*:(\S.*)$""", re.I)  # the same with no space: only these, `10:30` is text
_MORE = re.compile(r"\s|- |#|$")  # and a line that goes on from it
_INNER = re.compile(r"""(?:\s+(?:[-*+]\s+)?|-\s+)["']?dat[ea]["']?[ \t]*:""", re.I)  # a date in such a line
_STARRED = re.compile(r"[*+]\s+")  # a list too, but not one of a header
_NAME = r"([\w.](?:[\w .-]*[\w.-])?)"
# A pair in another shape: `name = value`, `**name:** value`, `**name**: value`, `**name: value**`.
_OTHER = re.compile(
    rf"""(\s+(?:[-*+]\s+)?|-\s+)?(?:["']?{_NAME}["']?[ \t]*="""
    rf"""|([*_]{{1,3}}){_NAME}[ \t]*(?:[:=]\3|\3[ \t]*[:=]|[:=](?=.*\3[ \t]*$)))"""
)
_PARENT = re.compile(r"\s*(?:[#|>].*)?$")  # the value of a name whose own lines follow
_JOINED = str.maketrans("", "", "\u00ad\u2060")  # inside a word: not even a space
_FAILURES = 2  # of the embeddings, or of the model, in a row: the service is down
_DAY = re.compile(r"(?<![0-9])[0-9]{4}-[0-9]{2}-[0-9]{2}(?![0-9])")
_CUTS = ("\n\n", "\n", ". ", " ")  # where to cut, the best first


class _BadFile(Exception):
    pass


def chunk(text: str, policy: ChunkPolicy) -> list[Chunk]:
    """The text cut in passages of at most `size` characters, each as it is written.

    With `table`, a passage that goes on with a table has its headings again before the rows.
    """
    chunks: list[Chunk] = []
    ahead = deque(tables(text) if policy.strategy == "table" else ())  # those not yet behind `start`
    start = 0
    while start < len(text):
        while ahead and ahead[0].end <= start:
            ahead.popleft()
        headings, end = _passage(text, start, ahead, policy)
        if not is_blank(passage := (headings + text[start:end]).strip()):
            chunks.append(Chunk(str(len(chunks)), passage, "", len(chunks)))
        if end == len(text):
            break
        start = _next_start(text, start, end, ahead, policy)
    return chunks


def _passage(text: str, start: int, ahead: Iterable[Table], policy: ChunkPolicy) -> tuple[str, int]:
    """The headings to repeat before the passage that begins at `start`, and where it ends."""
    headings = ""
    table = next(iter(ahead), None)
    if table is not None and table.start <= start:
        in_rows = start >= table.rows
        if in_rows:
            headings = text[table.start : table.rows].lstrip()
        first = next(_row_ends(text, table, start))
        at_line = start == table.start or (in_rows and text[start - 1] == "\n")
        if not at_line or not _fits(headings + text[start:first], policy):
            # A row alone, or the headings alone; what is longer than a passage is cut as text.
            stop = first if in_rows else table.rows
            return "", stop if _fits(text[start:stop], policy) else _end(text, start, policy.size, policy.strategy)
    end = _end(text, start, policy.size - len(headings), policy.strategy)
    table = next((table for table in ahead if table.end > end), None)
    if table is not None and table.start < end:
        whole = takewhile(lambda at: _fits(headings + text[start:at], policy), _row_ends(text, table, start))
        end = max(whole, default=table.start)
    return headings, end


def _row_ends(text: str, table: Table, start: int) -> Iterator[int]:
    """Where a passage that begins at `start` may end in the table: after each row, never after the headings alone."""
    at = max(start, table.rows)
    while True:
        at = text.find("\n", at, table.end) + 1 or table.end
        yield at
        if at == table.end:
            return


def _fits(passage: str, policy: ChunkPolicy) -> bool:
    return len(passage.strip()) <= policy.size


def _next_start(text: str, start: int, end: int, ahead: Iterable[Table], policy: ChunkPolicy) -> int:
    """Where the next passage begins: before `end` by the overlap, which takes nothing of a table."""
    following = max(start + 1, _word_start(text, end - policy.overlap, end, policy))
    for table in ahead:
        if table.start >= end:
            if table.start == end and (
                end - policy.overlap <= start  # it would repeat the whole passage
                or not _fits(text[following : next(_row_ends(text, table, end))], policy)
            ):
                return end
            break
        following = max(following, min(table.end, end))
    return following


def _end(text: str, start: int, size: int, strategy: str) -> int:
    end = start + size
    if end >= len(text):
        return len(text)
    if strategy != "fixed":
        for mark in _CUTS:
            found = text.rfind(mark, start + size // 2, end)
            if found >= 0:
                return found + len(mark)
    return end


def _word_start(text: str, start: int, end: int, policy: ChunkPolicy) -> int:
    """Where the overlap begins: at a word, not inside one."""
    if policy.strategy == "fixed" or start >= end or text[start - 1].isspace():
        return start
    found = re.compile(r"\s").search(text, start, end)
    return end if found is None else found.end()


def _read(path: Path) -> tuple[str, date | None]:
    if path.suffix.lower() not in SUFFIXES:
        raise _BadFile(f"not a document that can be read: only {', '.join(SUFFIXES + MEDIA_SUFFIXES)}")
    try:
        if path.stat().st_size > _LARGEST:
            raise _BadFile(f"larger than {_LARGEST // 1_000_000} MB")
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise _BadFile("not valid UTF-8") from None
    except OSError as exc:
        raise _BadFile(exc.strerror or "cannot be read") from None
    declared, text = _header(text)
    body = _clean(text)
    if is_blank(body):
        raise _BadFile("no text")
    return body, declared


def _clean(text: str) -> str:
    return visible_only(text.translate(_JOINED))


def date_in(name: str) -> date | None:
    """The day written in the name of a PDF or of an image, which declare none; None when in doubt."""
    try:
        days = {day(found) for found in _DAY.findall(name)}
    except ValueError:
        return None
    return days.pop() if len(days) == 1 else None


def declared_date(path: Path) -> date | None:
    """The date of a document as the index gives it; None also when it cannot be read."""
    if path.suffix.lower() not in SUFFIXES:
        return date_in(path.name)
    try:
        return _read(path)[1]
    except _BadFile:
        return None


@dataclass(frozen=True)
class _File:
    """A file to index: what it is now, and what is to be done of it."""

    given: str
    source: str
    path: Path
    digest: str = ""
    error: str | None = None  # it cannot be read as a document
    text: str = ""
    date: date | None = None
    choice: Choice | None = None  # of a PDF or an image that changed


def _look(
    paths: list[str], root: Path, known: dict[str, tuple[str, int]], policy: ChunkPolicy, readings: Readings, model: str,
    ruled_tables: ExtractMode,
) -> tuple[list[_File], dict[str, str]]:
    """The files, each once, and the paths that name none. Nothing is sent, and nothing changes."""
    files: dict[str, _File] = {}
    errors: dict[str, str] = {}
    for given in paths:
        try:
            source, path = _place(Path(given), root)
            if in_a_workspace(path):
                raise _BadFile("in the folder of the documents created by IRIS, which never cites itself")
        except _BadFile as error:
            errors[given] = str(error)
            continue
        if source in files:
            continue
        try:
            if path.suffix.lower() in MEDIA_SUFFIXES:
                files[source] = _look_at_media(
                    _File(given, source, path), known, policy, readings, model, ruled_tables
                )
            else:
                text, declared = _read(path)
                digest = hashlib.sha256(repr((text, declared, policy)).encode()).hexdigest()
                files[source] = _File(given, source, path, digest, None, text, declared)
        except (_BadFile, UnreadableDocument) as error:
            files[source] = _File(given, source, path, error=str(error))
    return list(files.values()), errors


def _look_at_media(
    file: _File, known: dict[str, tuple[str, int]], policy: ChunkPolicy, readings: Readings, model: str,
    ruled_tables: ExtractMode,
) -> _File:
    """One that did not change is not even opened as what it is."""
    ref = media_ref(file.path)
    try:
        with file.path.open("rb") as data:
            content = hashlib.file_digest(data, "sha256").hexdigest()
    except OSError as exc:
        raise _BadFile(exc.strerror or "cannot be read") from None
    how = (content, policy, model, INSTRUCTION_VERSION)
    # Added only where the setting can change the text: the other digests stay, and nothing is embedded again.
    if ref.mime_type == PDF_TYPE and ruled_tables is ExtractMode.TEXT:
        how += ("text", TABLES_VERSION)
    digest = hashlib.sha256(repr(how).encode()).hexdigest()
    same = known.get(file.source, ("", 0))[0] == digest
    choice = None if same else choose(ref, readings=readings, model=model, ruled_tables=ruled_tables)
    return replace(file, digest=digest, date=date_in(Path(file.source).name), choice=choice)


def _segments(
    file: _File, policy: ChunkPolicy, provider: LLMProvider | None, model: str, readings: Readings
) -> list[Chunk]:
    """Those of a file, in order; none has text of two pages."""
    if file.choice is None:
        pages, seen = [(None, file.text)], False
    else:
        ref = media_ref(file.path)
        read = extract(ref, file.choice.mode, provider=provider, model=model, readings=readings)
        numbered = ref.mime_type == PDF_TYPE
        pages = [(p.number if numbered else None, _clean(p.text)) for p in read.pages if p.text.strip() != BLANK_PAGE]
        seen = read.mode_used is ExtractMode.VISUAL
    cut = [(page, c.content) for page, text in pages for c in chunk(text, policy)]
    return [
        Chunk(f"{file.source}#{n}", text, file.source, n, date=file.date, page=page, seen=seen)
        for n, (page, text) in enumerate(cut)
    ]


def _header(text: str) -> tuple[date | None, str]:
    """The date the document declares, and its text without the header.

    Only lines `name: value` with a title or a date are a header: any other text between two rules
    is kept. Before it there may be only what is not seen. `data` is `date`. A date that cannot be
    read, two that differ, or one in another shape, with a digit and among pairs only, are an error,
    never ignored; one under another name is not of the document.
    """
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if not is_blank(line)), 0)
    first, lines = lines[start], lines[start + 1 :]
    if visible_only(first).strip() != "---":
        return None, text
    end = next((i for i, line in enumerate(lines) if line.rstrip() in ("---", first.rstrip())), None)
    names: set[str] = set()
    dates: list[str] = []
    whole, prose, sentence = True, False, False
    parent = misplaced = misshapen = False
    for line in lines[:end]:
        other, within, dated = _other(line)
        shaped = other == "date"
        if not shaped and (found := _KEY.match(line) or _CLOSE.match(line)):
            names.add(name := _named(found[1]))
            if name == "date":
                dates.append(found[2] or "")
            parent = _PARENT.match(found[2] or "") is not None
            continue
        inner = _INNER.match(line) is not None
        if shaped and dated:
            inner, misshapen = inner or within, misshapen or not (within or (parent and _STARRED.match(line)))
        prose = prose or not _MORE.match(line)
        sentence = sentence or not (other or _MORE.match(line))
        if not names or prose:
            whole = False
            if end is None:
                break  # the text begins here
        misplaced = misplaced or (not parent and inner)
    misplaced = misplaced and not dates and (end is None or not prose)
    if end is None:
        if dates or misplaced:
            raise _BadFile("its header has no end: close it with a line ---")
        return None, text
    if misplaced:
        raise _BadFile("its date is indented or in a list: write `date: 2025-03-10` at the start of a line")
    if misshapen and not sentence:
        raise _BadFile("its date is in a shape that cannot be read: write `date: 2025-03-10`")
    if not whole and dates:
        raise _BadFile("its header cannot be read: write one `name: value` a line")
    if not whole or not names & {"date", "title"}:
        return None, text
    declared = {_date(value) for value in dates}
    if len(declared) > 1:
        raise _BadFile("it declares two different dates: leave one, written as 2025-03-10")
    return next(iter(declared), None), "\n".join(lines[end + 1 :])


def _other(line: str) -> tuple[str | None, bool, bool]:
    """The name of a pair in another shape, if it is indented or in a list, and if its value has a digit."""
    starred = _STARRED.match(line)
    start = starred.end() if starred else 0
    if found := _OTHER.match(line, start):
        name, value, within = found[2] or found[4], line[found.end() :], found[1] is not None
    elif starred and (found := _KEY.match(line, start) or _CLOSE.match(line, start)):
        name, value, within = found[1], found[2] or "", False
    else:
        return None, False, False
    return _named(name), within, re.search(r"\d", value) is not None


def _named(name: str) -> str:
    return "date" if name.lower() == "data" else name.lower()


def _date(value: str) -> date:
    try:
        return day(value.strip().strip("'\""))
    except ValueError:
        raise _BadFile("its date is not valid: write it as 2025-03-10") from None


def _place(path: Path, root: Path) -> tuple[str, Path]:
    """Its path from `root`, which names it, and the file to read; a link has the name of the link."""
    for path, root in ((Path(os.path.abspath(path)), Path(os.path.abspath(root))), (path.resolve(), root.resolve())):
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            if invisible(name) is not None:
                raise _BadFile("its name has characters that cannot be shown")
            return name, path
    raise _BadFile(f"outside the folder of the documents, {root}")


def ingest(
    paths: list[str],
    *,
    index: DocumentIndex | None = None,
    embeddings: Embeddings | None = None,
    policy: ChunkPolicy | None = None,
    root: Path | None = None,
    provider: LLMProvider | None = None,
    model: str | None = None,
    readings: Readings | None = None,
    ruled_tables: ExtractMode | None = None,
) -> IngestReport:
    """Index these files, each whole or not at all; the rest of the index stays as it is.

    A document is named by its path from `root`. One that did not change is not embedded again.
    One whose embeddings fail stays as it was, and is an error; after two in a row the others are not tried.
    The same for the pages of PDFs and images that `provider`, of name `model`, is shown; those in
    `readings` are not sent again. Without a `policy` the chunking is `CHUNKING`.
    `ruled_tables` is that of `choose`; None is that of the settings when they are read, else `VISUAL`.
    """
    if not paths:
        return IngestReport()
    policy = CHUNKING if policy is None else policy
    if index is None or embeddings is None or root is None or provider is None or model is None or readings is None:
        settings = load_settings()
        root = settings.docs_path if root is None else root
        embeddings = embeddings_from_config(settings) if embeddings is None else embeddings
        if index is None:  # not `or`: an empty one is false
            index = DocumentIndex(settings.index_path, embedding_name(embeddings))
        model = settings.model if model is None else model
        readings = Readings(settings.readings_path) if readings is None else readings
        ruled_tables = settings.ruled_tables if ruled_tables is None else ruled_tables
    ruled_tables = ExtractMode(ruled_tables or ExtractMode.VISUAL)
    files, errors = _look(paths, root, index.digests(), policy, readings, model, ruled_tables)
    if provider is None and _to_send(files):
        provider = create_provider(settings)
    return _ingest(files, errors, index, embeddings, policy, provider, model, readings)[0]


def _to_send(files: list[_File]) -> int:
    """The pages the model has still to be shown; those of two files with the same content are shown once."""
    return len({(file.digest, page) for file in files if file.choice is not None for page in file.choice.to_send})


def _ingest(
    looked: list[_File], errors: dict[str, str], index: DocumentIndex, embeddings: Embeddings, policy: ChunkPolicy,
    provider: LLMProvider | None, model: str, readings: Readings,
) -> tuple[IngestReport, bool]:  # fmt: skip
    """Also whether the embeddings, or the model, failed for some document."""
    files = segments = failures = unread = 0
    failed = False
    errors = dict(errors)
    known = index.digests()
    for file in looked:
        if file.error is not None:
            errors[file.given] = file.error
            index.remove(file.source)
            continue
        if known.get(file.source, ("", 0))[0] == file.digest:
            segments += known[file.source][1]
            files += 1
            continue
        if failures == _FAILURES:
            errors[file.given] = "not tried: the embeddings are failing"
            continue
        asks = file.choice is not None and bool(file.choice.to_send)
        if asks and unread == _FAILURES:
            errors[file.given] = "not tried: the model that reads the pages is failing"
            continue
        try:
            cut = _segments(file, policy, provider, model, readings)
        except (ProviderError, UnreadableDocument) as error:
            down = isinstance(error, ProviderError)
            errors[file.given] = "the model that reads the pages could not be reached" if down else str(error)
            unread += down
            failed = True
            continue
        if asks:
            unread = 0
        if not cut:
            errors[file.given] = "no text"
            index.remove(file.source)
            continue
        try:
            vectors = embeddings.embed_documents([c.content for c in cut])
        except EmbeddingError as error:
            errors[file.given] = str(error)
            failures += 1
            failed = True
            continue
        failures = 0
        index.replace(file.source, cut, vectors, file.digest)
        segments += len(cut)
        files += 1
    return IngestReport(files, segments, errors), failed


def found_in(folder: Path) -> list[str]:
    """The documents of the folder, without hidden files and folders and without the Workspaces of IRIS."""
    return sorted(
        str(path)
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUFFIXES + MEDIA_SUFFIXES
        and not any(part.startswith(".") for part in path.relative_to(folder).parts)
        and not in_a_workspace(path)
    )


def _run(paths: list[str], settings: Settings, anew: bool, most_pages: int) -> IngestReport:
    folder, whole = settings.docs_path, not paths
    if whole and not folder.is_dir():
        raise ConfigError(f"{folder} is not a folder: make it and put the documents there")
    if whole and in_a_workspace(folder):  # every document would be left out, and the index emptied
        raise ConfigError(
            f"{folder} is in a folder where IRIS writes its documents, which are never searched: nothing was done. "
            "Keep your documents in another folder, and name it in IRIS_DOCS"
        )
    paths = paths or found_in(folder)
    embeddings = embeddings_from_config(settings)
    model = embedding_name(embeddings)
    readings = Readings(settings.readings_path)
    policy = CHUNKING
    with writer(settings.index_path):
        good = None  # the index there now, when it can be used
        try:
            good = DocumentIndex(settings.index_path, model)
        except IndexUnusable:  # of another model, or damaged
            if not whole:
                raise
        index = DocumentIndex(settings.index_path, model, anew=True) if anew or good is None else good
        try:
            files, errors = _look(
                paths, folder, index.digests(), policy, readings, settings.model, settings.ruled_tables
            )
            pages = _to_send(files)
            if pages > most_pages:
                raise ConfigError(
                    f"{pages} pages would be sent to the model to be read, more than {most_pages}: "
                    f"nothing was done. To send them, --max-pages {pages}"
                )
            provider = create_provider(settings) if pages else None
            print(f"the texts are sent to OpenAI to be indexed ({model})", flush=True)
            if pages:
                many = "1 page is" if pages == 1 else f"{pages} pages are"
                print(f"{many} sent to the model ({settings.model}) to be read", flush=True)
            if index is good and whole:
                wanted = {Path(path).relative_to(folder).as_posix() for path in paths}
                for document in index.documents():
                    if document.source_ref not in wanted:
                        index.remove(document.source_ref)
                        print(f"removed: {one_line(document.source_ref)}")
            report, failed = _ingest(files, errors, index, embeddings, policy, provider, settings.model, readings)
            if index is good or not failed or (report.indexed_files and good is None):
                index.commit()
            else:
                print("iris: the index is the one of before", file=sys.stderr)
            return report
        finally:
            index.discard()  # nothing, once committed
            index.close()
            if good is not None:
                good.close()


def _pages(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("a whole number above 0")
    return int(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m iris.rag.ingest", description="Index the documents.")
    parser.add_argument("paths", nargs="*", metavar="FILE", help="only these, in place of the whole folder")
    parser.add_argument("--anew", action="store_true", help="every document again, also those that did not change")
    parser.add_argument(
        "--max-pages", type=_pages, default=MOST_PAGES, metavar="N",
        help="how many pages of PDFs and images may be shown to the model (default: %(default)s)",
    )  # fmt: skip
    given = parser.parse_args(argv)
    if given.anew and given.paths:
        parser.error("--anew is for the whole folder")
    try:
        report = _run(given.paths, load_settings(), given.anew, given.max_pages)
    except (ConfigError, IndexUnusable) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    print(f"{report.indexed_files} files indexed, {report.indexed_chunks} segments")
    for path, why in report.errors.items():
        print(f"not indexed: {one_line(path)}: {why}", file=sys.stderr)
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
