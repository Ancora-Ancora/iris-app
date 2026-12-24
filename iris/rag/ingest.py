"""Documents become Segments in the index.

    python -m iris.rag.ingest            the whole folder of the documents
    python -m iris.rag.ingest FILE ...   these only
    python -m iris.rag.ingest --anew     every document again, in an index made from nothing
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

from iris.config import ConfigError, Settings, load_settings
from iris.harness.problems import one_line
from iris.rag.embeddings import EmbeddingError, Embeddings, embedding_name, embeddings_from_config
from iris.rag.index import DocumentIndex, IndexUnusable, writer
from iris.schemas.knowledge import Chunk, ChunkPolicy, IngestReport, day
from iris.schemas.text import invisible, is_blank, visible_only

SUFFIXES = (".md", ".txt")
_LARGEST = 5_000_000  # bytes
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
_FAILURES = 2  # of the embeddings in a row: the service is down
_CUTS = ("\n\n", "\n", ". ", " ")  # where to cut, the best first


class _BadFile(Exception):
    pass


def chunk(text: str, policy: ChunkPolicy) -> list[Chunk]:
    """The text cut in passages of at most `size` characters, each as it is written."""
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = _end(text, start, policy)
        if not is_blank(passage := text[start:end].strip()):
            chunks.append(Chunk(str(len(chunks)), passage, "", len(chunks)))
        if end == len(text):
            break
        start = max(start + 1, _word_start(text, end - policy.overlap, end, policy))
    return chunks


def _end(text: str, start: int, policy: ChunkPolicy) -> int:
    end = start + policy.size
    if end >= len(text):
        return len(text)
    if policy.strategy == "recursive":
        for mark in _CUTS:
            found = text.rfind(mark, start + policy.size // 2, end)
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
        raise _BadFile(f"not a document that can be read: only {', '.join(SUFFIXES)}")
    try:
        if path.stat().st_size > _LARGEST:
            raise _BadFile(f"larger than {_LARGEST // 1_000_000} MB")
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise _BadFile("not valid UTF-8") from None
    except OSError as exc:
        raise _BadFile(exc.strerror or "cannot be read") from None
    declared, text = _header(text)
    body = visible_only(text.translate(_JOINED))
    if is_blank(body):
        raise _BadFile("no text")
    return body, declared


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
    policy: ChunkPolicy = ChunkPolicy(),
    root: Path | None = None,
) -> IngestReport:
    """Index these files, each whole or not at all; the rest of the index stays as it is.

    A document is named by its path from `root`. One that did not change is not embedded again.
    One whose embeddings fail stays as it was, and is an error; after two in a row the others are not tried.
    """
    if not paths:
        return IngestReport()
    return _ingest(paths, index, embeddings, policy, root)[0]


def _ingest(
    paths: list[str], index: DocumentIndex | None, embeddings: Embeddings | None, policy: ChunkPolicy, root: Path | None
) -> tuple[IngestReport, bool]:
    """Also whether the embeddings of some document failed."""
    if index is None or embeddings is None or root is None:
        settings = load_settings()
        root = root or settings.docs_path
        embeddings = embeddings or embeddings_from_config(settings)
        index = index or DocumentIndex(settings.index_path, embedding_name(embeddings))
    files = segments = failures = 0
    failed = False
    errors: dict[str, str] = {}
    known, seen = index.digests(), set()
    for given in paths:
        try:
            source, path = _place(Path(given), root)
        except _BadFile as error:
            errors[given] = str(error)
            continue
        if source in seen:
            continue
        seen.add(source)
        try:
            text, declared = _read(path)
        except _BadFile as error:
            errors[given] = str(error)
            index.remove(source)
            continue
        digest = hashlib.sha256(repr((text, declared, policy)).encode()).hexdigest()
        if known.get(source, ("", 0))[0] == digest:
            segments += known[source][1]
        elif failures == _FAILURES:
            errors[given] = "not tried: the embeddings are failing"
            continue
        else:
            cut = [replace(c, id=f"{source}#{c.position}", source_ref=source, date=declared) for c in chunk(text, policy)]
            try:
                vectors = embeddings.embed_documents([c.content for c in cut])
            except EmbeddingError as error:
                errors[given] = str(error)
                failures += 1
                failed = True
                continue
            failures = 0
            index.replace(source, cut, vectors, digest)
            segments += len(cut)
        files += 1
    return IngestReport(files, segments, errors), failed


def found_in(folder: Path) -> list[str]:
    """The documents of the folder; hidden files and folders are left out."""
    return sorted(
        str(path)
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUFFIXES
        and not any(part.startswith(".") for part in path.relative_to(folder).parts)
    )


def _run(paths: list[str], settings: Settings, anew: bool) -> IngestReport:
    folder, whole = settings.docs_path, not paths
    if whole and not folder.is_dir():
        raise ConfigError(f"{folder} is not a folder: make it and put the documents there")
    paths = paths or found_in(folder)
    embeddings = embeddings_from_config(settings)
    model = embedding_name(embeddings)
    print(f"the texts are sent to OpenAI to be indexed ({model})", flush=True)
    with writer(settings.index_path):
        good = None  # the index there now, when it can be used
        try:
            good = DocumentIndex(settings.index_path, model)
        except IndexUnusable:  # of another model, or damaged
            if not whole:
                raise
        index = DocumentIndex(settings.index_path, model, anew=True) if anew or good is None else good
        try:
            if index is good and whole:
                wanted = {Path(path).relative_to(folder).as_posix() for path in paths}
                for document in index.documents():
                    if document.source_ref not in wanted:
                        index.remove(document.source_ref)
                        print(f"removed: {one_line(document.source_ref)}")
            report, failed = _ingest(paths, index, embeddings, ChunkPolicy(), folder)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m iris.rag.ingest", description="Index the documents.")
    parser.add_argument("paths", nargs="*", metavar="FILE", help="only these, in place of the whole folder")
    parser.add_argument("--anew", action="store_true", help="every document again, also those that did not change")
    given = parser.parse_args(argv)
    if given.anew and given.paths:
        parser.error("--anew is for the whole folder")
    try:
        report = _run(given.paths, load_settings(), given.anew)
    except (ConfigError, IndexUnusable) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    print(f"{report.indexed_files} files indexed, {report.indexed_chunks} segments")
    for path, why in report.errors.items():
        print(f"not indexed: {one_line(path)}: {why}", file=sys.stderr)
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
