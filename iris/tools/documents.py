"""crea_documento: writes a PDF or DOCX in the Workspace of the person, from a Markdown text.

A file that is there is replaced only with a yes, by the document drawn before asking.
"""

import unicodedata
from collections.abc import Callable
from pathlib import Path

from iris.harness.typeset import NotDrawable, typeset
from iris.schemas.effect import Effect, FileChange
from iris.schemas.text import is_blank
from iris.schemas.tools import RiskLevel, ToolError, ToolSpec
from iris.tools.files import shown_file
from iris.workspace.workspace import NotAFile, ThroughLink, Workspace, WorkspaceError

NAME = "crea_documento"
LONGEST = 200_000  # characters of Markdown
_FORMATS = ("pdf", "docx")

SPEC = ToolSpec(
    name=NAME,
    description=(
        "Creates a PDF or DOCX file for the person, drawn from a Markdown text: headings, lists, tables, "
        "quotes, code, rules, bold, italic and links; an image becomes its description and HTML stays text. "
        "The file goes among the person's own files, in the folder of the documents you create. "
        "With the name of a file that is there it replaces it, once the person approves. "
        "A PDF cannot hold emoji or scripts such as Japanese, Hebrew and Arabic; a DOCX can. "
        "It gives the path of the file: give that path in your answer."
    ),
    parameters={
        "type": "object",
        "properties": {
            "markdown": {"type": "string", "minLength": 1, "description": "The whole text of the document."},
            "formato": {"type": "string", "enum": list(_FORMATS)},
            "nome": {
                "type": "string", "minLength": 1,
                "description": "Name of the file, with subfolders if wanted; the extension may be left out.",
            },
        },
        "required": ["markdown", "formato", "nome"],
        "additionalProperties": False,
    },
    risk=RiskLevel.SIDE_EFFECT,
)  # fmt: skip


class _CreaDocumento:
    def __init__(self, workspace: Workspace, on_file: Callable[[FileChange], None] | None) -> None:
        self._workspace, self._on_file = workspace, on_file

    def resolve(self, markdown: str, formato: str, nome: str) -> Effect:
        if len(markdown) > LONGEST:
            raise ToolError(f"the text is too long: a document holds at most {LONGEST:,} characters")
        if is_blank(markdown):
            raise ToolError("the text is blank: there is nothing to write")
        path = _path(nome, formato)
        try:
            seen = self._workspace.look(path)
            # Drawn once: what is asked about is what is written.
            data = typeset(markdown, formato, Path(path).stem)
        except (ThroughLink, NotAFile):
            # The name last: it may be long, and the end of an error is cut.
            raise ToolError(
                "a folder or a link has the name or a part of it, and no document is written over or "
                f'through one: choose another one, not "{path}"'
            ) from None
        except (WorkspaceError, NotDrawable) as error:
            raise ToolError(str(error)) from None

        def create() -> str:
            return self._write("created", lambda: self._workspace.create(path, data))

        if seen is None:
            return Effect(create)

        def replace() -> str:
            return self._write("replaced", lambda: self._workspace.replace(seen, data))

        shown = shown_file("replace_file", seen, markdown, formato)
        return Effect(create, shown, replace, self._workspace.folder / seen.path)

    def _write(self, what: str, write: Callable[[], str]) -> str:
        try:
            path = write()
        except WorkspaceError as error:
            raise ToolError(str(error)) from None
        if self._on_file is not None:
            self._on_file(FileChange(what, self._workspace.folder / path))
        return path


def make(workspace: Workspace, on_file: Callable[[FileChange], None] | None = None) -> _CreaDocumento:
    """`on_file` is told of the file as soon as it is written, so a Run cut short still tells it."""
    return _CreaDocumento(workspace, on_file)


def _path(nome: str, formato: str) -> str:
    """The path of the file that `nome` asks for, with the extension of the format."""
    name = nome.strip()
    if not name or name.split("/")[-1] in ("", ".", ".."):  # `Path` would drop the end and write a file
        raise ToolError("the name is that of a folder or is blank: name the file")
    *folders, last = Path(name).parts
    if any(map(is_blank, (*folders, Path(last).stem))):
        raise ToolError("a part of the name cannot be seen: write it with visible characters")
    if any(unicodedata.category(char) in ("Cc", "Zl", "Zp") for char in name):
        raise ToolError("the name is on one line, without control characters")
    extension = Path(name).suffix.lower().removeprefix(".")
    if extension == formato:
        return name
    if extension in _FORMATS:
        raise ToolError(f"the name ends in .{extension} and the format is {formato}: make them agree")
    return f"{name}.{formato}"
