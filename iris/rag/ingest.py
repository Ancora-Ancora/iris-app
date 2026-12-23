"""Documents become Segments in the index.

    python -m iris.rag.ingest            the whole folder of the documents
    python -m iris.rag.ingest FILE ...   these only
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

from iris.config import ConfigError, Settings, load_settings
from iris.harness.problems import one_line
from iris.rag.embeddings import EmbeddingError, Embeddings, embedding_name, embeddings_from_config
from iris.rag.index import DocumentIndex, IndexUnusable
from iris.schemas.knowledge import Chunk, ChunkPolicy, IngestReport
from iris.schemas.text import is_blank, visible_only

SUFFIXES = (".md", ".txt")
_LARGEST = 5_000_000  # bytes
_HEADER = re.compile(r"\A---[ \t]*\n(.*?)^---[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE)
_DATE = re.compile(r"^date[ \t]*:(.*)$", re.MULTILINE)
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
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
    body = visible_only(text[header.end() :] if header else text)
    if is_blank(body):
        raise _BadFile("no text")
    return body, _declared(header[1]) if header else None


def _declared(header: str) -> date | None:
    found = _DATE.search(header)
    if found is None:
        return None
    value = found[1].strip().strip("'\"")
    try:
        if not _DAY.fullmatch(value):
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise _BadFile("its date is not valid: write it as 2025-03-10") from None


def _name(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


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
    `EmbeddingError` leaves the document it met, and those after it, as they were.
    """
    if not paths:
        return IngestReport()
    if index is None or embeddings is None or root is None:
        settings = load_settings()
        root = root or settings.docs_path
        embeddings = embeddings or embeddings_from_config(settings)
        index = index or DocumentIndex(settings.index_path, embedding_name(embeddings))
    files = segments = 0
    errors: dict[str, str] = {}
    known, seen = index.digests(), set()
    for given in paths:
        source = _name(Path(given), root)
        if source in seen:
            if given not in errors:
                errors[given] = "another document given has the same name"
            continue
        try:
            text, day = _read(Path(given))
        except _BadFile as error:
            errors[given] = str(error)
            index.remove(source)
            continue
        seen.add(source)
        digest = hashlib.sha256(repr((text, day, policy)).encode()).hexdigest()
        if known.get(source, ("", 0))[0] == digest:
            segments += known[source][1]
        else:
            cut = [replace(c, id=f"{source}#{c.position}", source_ref=source, date=day) for c in chunk(text, policy)]
            index.replace(source, cut, embeddings.embed_documents([c.content for c in cut]), digest)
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


def _run(paths: list[str], settings: Settings) -> IngestReport:
    whole = not paths
    if whole and not settings.docs_path.is_dir():
        raise ConfigError(f"{settings.docs_path} is not a folder: make it and put the documents there")
    paths = paths or found_in(settings.docs_path)
    embeddings = embeddings_from_config(settings)
    print(f"the texts are sent to OpenAI to be indexed ({embedding_name(embeddings)})", flush=True)
    index = DocumentIndex(settings.index_path, embedding_name(embeddings), anew=whole)
    if whole:
        wanted = {_name(Path(path), settings.docs_path) for path in paths}
        for document in index.documents():
            if document.source_ref not in wanted:
                index.remove(document.source_ref)
                print(f"removed: {one_line(document.source_ref)}")
    return ingest(paths, index=index, embeddings=embeddings, root=settings.docs_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m iris.rag.ingest", description="Index the documents.")
    parser.add_argument("paths", nargs="*", metavar="FILE", help="only these, in place of the whole folder")
    given = parser.parse_args(argv)
    try:
        report = _run(given.paths, load_settings())
    except (ConfigError, IndexUnusable, EmbeddingError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    print(f"{report.indexed_files} files indexed, {report.indexed_chunks} segments")
    for path, why in report.errors.items():
        print(f"not indexed: {one_line(path)}: {why}", file=sys.stderr)
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
