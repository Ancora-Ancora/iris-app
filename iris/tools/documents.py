"""crea_documento: writes a new PDF or DOCX in the Workspace of the person, from a Markdown text."""

import unicodedata
from collections.abc import Callable
from pathlib import Path

from iris.harness.typeset import NotDrawable, typeset
from iris.schemas.text import is_blank
from iris.schemas.tools import RiskLevel, ToolError, ToolSpec
from iris.workspace.workspace import LEFT_OUT, Workspace, WorkspaceError

NAME = "crea_documento"
LONGEST = 200_000  # characters of Markdown
_FORMATS = ("pdf", "docx")

SPEC = ToolSpec(
    name=NAME,
    description=(
        "Creates a new PDF or DOCX file for the person, drawn from a Markdown text: headings, lists, tables, "
        "quotes, code, rules, bold, italic and links; an image becomes its description and HTML stays text. "
        "The file goes among the person's own files, in the folder of the documents you create. "
        "It never replaces a file: choose another name. A PDF cannot hold emoji or scripts such as Japanese, "
        "Hebrew and Arabic; a DOCX can. It gives the path of the file: give that path in your answer."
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


def make(workspace: Workspace, on_created: Callable[[Path], None] | None = None) -> Callable[..., str]:
    """`on_created` gets the full path as soon as the file is written, so a Run cut short still tells it."""

    def crea_documento(markdown: str, formato: str, nome: str) -> str:
        if len(markdown) > LONGEST:
            raise ToolError(f"the text is too long: a document holds at most {LONGEST:,} characters")
        if is_blank(markdown):
            raise ToolError("the text is blank: there is nothing to write")
        path = _path(nome, formato)
        try:
            workspace.check_free(path)  # spares the drawing; `create` decides
            data = typeset(markdown, formato, Path(path).stem)
            created = workspace.create(path, data)
        except (WorkspaceError, NotDrawable) as error:
            raise ToolError(str(error)) from None
        if on_created is not None:
            on_created(workspace.folder / created)
        return created

    return crea_documento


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
    if any(part.startswith(LEFT_OUT) and part != ".." for part in Path(name).parts):  # `..` is the Workspace's to refuse
        raise ToolError("no part of the name may start with a dot or with ~$: the file would not be listed")
    extension = Path(name).suffix.lower().removeprefix(".")
    if extension == formato:
        return name
    if extension in _FORMATS:
        raise ToolError(f"the name ends in .{extension} and the format is {formato}: make them agree")
    return f"{name}.{formato}"
