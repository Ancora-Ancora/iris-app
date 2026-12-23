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
from iris.rag.index import DocumentIndex, IndexUnusable
from iris.schemas.knowledge import Chunk, ChunkPolicy, IngestReport, day
from iris.schemas.text import invisible, is_blank, visible_only

SUFFIXES = (".md", ".txt")
_LARGEST = 5_000_000  # bytes
_FIELD = r"(?:[\w-][\w -]*:.*|[ \t]+\S.*|-[ \t].*|#.*|[ \t]*)\n"  # a line of a header; any other is text of the document
_HEADER = re.compile(rf"\A---[ \t]*\n((?:(?!---){_FIELD})*)---[ \t]*(?:\n|\Z)")
_OPEN = re.compile(rf"\A---[ \t]*\n(?:(?!---){_FIELD})*?date[ \t]*:")
_JOINED = str.maketrans("", "", "\u00ad\u2060")  # inside a word: not even a space
_FAILURES = 2  # of the embeddings in a row: the service is down
_DATE = re.compile(r"^date[ \t]*:(.*)$", re.MULTILINE)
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
    header = _HEADER.match(text)
    if header is None and _OPEN.match(text):
        raise _BadFile("its header has no end: close it with a line ---")
    body = visible_only((text[header.end() :] if header else text).translate(_JOINED))
    if is_blank(body):
        raise _BadFile("no text")
    return body, _declared(header[1]) if header else None


def _declared(header: str) -> date | None:
    found = _DATE.search(header)
    if found is None:
        return None
    value = found[1].strip().strip("'\"")
    try:
        return day(value)
    except ValueError:
        raise _BadFile("its date is not valid: write it as 2025-03-10") from None


def _name(path: Path, root: Path) -> str:
    """Its path from `root`; a link has the name of the link."""
    for path, root in ((Path(os.path.abspath(path)), Path(os.path.abspath(root))), (path.resolve(), root.resolve())):
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            if invisible(name) is not None:
                raise _BadFile("its name has characters that cannot be shown")
            return name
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
    if index is None or embeddings is None or root is None:
        settings = load_settings()
        root = root or settings.docs_path
        embeddings = embeddings or embeddings_from_config(settings)
        index = index or DocumentIndex(settings.index_path, embedding_name(embeddings))
    files = segments = failures = 0
    errors: dict[str, str] = {}
    known, seen = index.digests(), set()
    for given in paths:
        try:
            source = _name(Path(given), root)
        except _BadFile as error:
            errors[given] = str(error)
            continue
        if source in seen:
            continue
        seen.add(source)
        try:
            text, declared = _read(Path(given))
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
                continue
            failures = 0
            index.replace(source, cut, vectors, digest)
            segments += len(cut)
        files += 1
    return IngestReport(files, segments, errors)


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
    index = None
    if not anew:
        try:
            index = DocumentIndex(settings.index_path, model)
        except IndexUnusable:  # of another model, or damaged
            if not whole:
                raise
    if index is None:
        index = DocumentIndex(settings.index_path, model, anew=True)
    elif whole:
        wanted = {Path(path).relative_to(folder).as_posix() for path in paths}
        for document in index.documents():
            if document.source_ref not in wanted:
                index.remove(document.source_ref)
                print(f"removed: {one_line(document.source_ref)}")
    try:
        report = ingest(paths, index=index, embeddings=embeddings, root=folder)
        if report.indexed_files or not report.errors:
            index.commit()
        return report
    finally:
        index.discard()  # nothing, once committed
        index.close()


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
