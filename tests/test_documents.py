"""crea_documento: a Markdown of the model becomes a file of the Workspace, and nothing else changes."""

import io
import json
import os
from pathlib import Path

import docx
import pdfplumber
import pytest

from iris.config import load_settings
from iris.files import Outside, open_files
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.budget import Meter
from iris.harness.context_archive import ContextArchive
from iris.harness.scripted import ScriptedProvider, answer
from iris.harness.tool_turn import DENIED, handle_calls
from iris.harness.typeset import NotDrawable, typeset
from iris.mock_backend.store import Store
from iris.rag.embeddings import embedding_name
from iris.rag.index import DocumentIndex
from iris.rag.ingest import ingest, main
from iris.rag.scripted import WordEmbeddings
from iris.schemas.effect import FileChange
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools import build_registry, documents, read_document
from iris.workspace.workspace import Workspace

MARKDOWN = "# Riepilogo di marzo\n\n- Attività svolte\n- Perché costa 40 €\n\nLa relazione è pronta.\n"
ELEMENTS = ["Riepilogo di marzo", "Attività svolte", "Perché costa 40 €", "La relazione è pronta."]


class Desk:
    """A Workspace, the registry that writes in it, and the documents it was told of."""

    def __init__(self, workspace: Workspace) -> None:
        self.folder = workspace.folder
        self.changes: list[FileChange] = []
        self.make = documents.make(workspace, self.changes.append)
        self.registry = build_registry(Store(), workspace=workspace, on_file=self.changes.append)

    @property
    def created(self) -> list[Path]:
        return [change.path for change in self.changes]

    def create(self, nome: str = "riepilogo", formato: str = "pdf", markdown: str = MARKDOWN, **more):
        arguments = {"markdown": markdown, "formato": formato, "nome": nome, **more}
        return self.registry.execute(ToolCall("c", "crea_documento", json.dumps(arguments)))

    def ask(self, answer, nome: str = "riepilogo", formato: str = "pdf", markdown: str = MARKDOWN, meanwhile=None):
        """The call as a turn handles it; `answer` None is a gate that by mistake asks nobody."""
        self.asked: list[str] = []

        def say(question: str) -> bool:
            self.asked.append(question)
            if meanwhile:
                meanwhile()
            return answer

        gate = ApprovalGate(self.registry, say)
        if answer is None:
            gate.requires_approval = lambda call: False
        arguments = {"markdown": markdown, "formato": formato, "nome": nome}
        call = ToolCall("c", "crea_documento", json.dumps(arguments))
        (outcome,) = handle_calls([call], "tool_calls", self.registry, gate)
        return outcome.result


@pytest.fixture
def desk(tmp_path) -> Desk:
    return Desk(Workspace(tmp_path / "files", "anna"))


def tree(folder: Path) -> dict:
    """Everything under the folder: the bytes of each file, the target of each link."""
    found = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            found[path] = os.readlink(path)
        else:
            found[path] = None if path.is_dir() else path.read_bytes()
    return found


def text_of(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() for page in pdf.pages)
    return "\n".join(p.text for p in docx.Document(io.BytesIO(path.read_bytes())).paragraphs)


def test_both_formats(desk):  # AC10
    for formato in ("pdf", "docx"):
        result = desk.create(formato=formato)
        assert (result.content, result.error) == (f"riepilogo.{formato}", None)
        assert all(element in text_of(desk.folder / result.content) for element in ELEMENTS)
    title = docx.Document(desk.folder / "riepilogo.docx").paragraphs[0]
    assert (title.text, title.style.name) == ("Riepilogo di marzo", "Heading 1")
    assert desk.created == [desk.folder / "riepilogo.pdf", desk.folder / "riepilogo.docx"]


def test_the_owner_is_not_an_argument(desk):
    [spec] = [s for s in desk.registry.specs() if s.name == "crea_documento"]
    assert set(spec.parameters["properties"]) == set(spec.parameters["required"]) == {"markdown", "formato", "nome"}
    assert "unknown field" in desk.create(user_id="luca").error
    assert not desk.folder.exists()
    assert desk.registry.risk("crea_documento") is RiskLevel.SIDE_EFFECT
    call = ToolCall("c", "crea_documento", "{}")
    assert not ApprovalGate(desk.registry, deny_all).requires_approval(call)


@pytest.mark.parametrize(
    "nome, path",
    [
        ("riepilogo", "riepilogo.pdf"),
        ("v1.2", "v1.2.pdf"),
        ("relazioni/marzo.pdf", "relazioni/marzo.pdf"),
        ("Marzo.PDF", "Marzo.PDF"),
        (" riepilogo ", "riepilogo.pdf"),
    ],
)
def test_names(desk, nome, path):
    result = desk.create(nome)
    assert (result.content, result.error) == (path, None)
    assert (desk.folder / path).read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize(
    "nome",
    [
        "riepilogo.docx", "riepilogo.DOCX", ".nascosto", ".cartella/riepilogo", "cartella/", "cartella/.",
        " ", ".", "..", "x/..", "a\nb", "../../fuori.pdf", "/tmp/x.pdf", "collegamento.pdf", "fuori/x.pdf",
        "\u3164", "\u2800", "\u200d", "\u3164.pdf", "cartella/\u3164", "\u3164/riepilogo",
        "sub/~$riepilogo", "~$sub/riepilogo", "sub/~$altra/riepilogo.pdf",  # as the lock files of Office: File leaves them out
    ],
)  # fmt: skip
def test_names_refused(desk, tmp_path, nome):
    (tmp_path / "altrove").mkdir()
    desk.folder.mkdir(parents=True)
    (desk.folder / "collegamento.pdf").symlink_to(tmp_path / "altrove" / "x.pdf")
    (desk.folder / "fuori").symlink_to(tmp_path / "altrove")
    before = tree(tmp_path)
    result = desk.create(nome)
    assert result.error and str(tmp_path) not in result.error
    assert tree(tmp_path) == before and desk.created == []


@pytest.mark.parametrize("answer", [True, False, None])
def test_the_same_name(desk, monkeypatch, answer):  # AC11
    assert desk.ask(answer).content == "riepilogo.pdf" and desk.asked == []
    before = (desk.folder / "riepilogo.pdf").read_bytes()
    drawn = []

    def draw(*args):
        drawn.append(typeset(*args))
        return drawn[-1]

    monkeypatch.setattr(documents, "typeset", draw)
    result = desk.ask(answer, markdown="Altro")

    assert len(drawn) == 1  # once for the check, the question and the write
    if answer:
        assert (result.content, result.error, result.approved) == ("riepilogo.pdf", None, True)
        assert (desk.folder / "riepilogo.pdf").read_bytes() == drawn[0]
        assert [change.what for change in desk.changes] == ["created", "replaced"]
    else:
        assert result.error == DENIED if answer is False else "nothing is replaced" in result.error
        assert (desk.folder / "riepilogo.pdf").read_bytes() == before and len(desk.changes) == 1
    assert len(desk.asked) == (answer is not None)


def test_the_question_names_the_format_and_shows_the_markdown(desk):
    desk.create(formato="docx")
    desk.ask(False, formato="docx", markdown="# Nuovo\nTesto")

    first, place, *text = desk.asked[0].split("\n")
    assert first.startswith("crea_documento replaces riepilogo.docx (")
    assert first.endswith(") with a new DOCX; its content will be lost")
    assert (place, text) == (str(desk.folder / "riepilogo.docx"), ["| # Nuovo", "| Testo"])


def test_a_document_changed_while_the_question_waits(desk):
    desk.create()
    target = desk.folder / "riepilogo.pdf"

    result = desk.ask(True, markdown="Altro", meanwhile=lambda: target.write_bytes(b"di un altro"))

    assert "changed, removed or replaced" in result.error
    assert target.read_bytes() == b"di un altro" and len(desk.changes) == 1


@pytest.mark.parametrize("taken", ["folder", "link", "link nowhere", "link to a folder", "pipe"])
def test_a_name_taken_by_what_is_no_file(desk, tmp_path, taken):
    desk.create("altro")
    place = desk.folder / "riepilogo.pdf"
    if taken == "folder":
        place.mkdir()
    elif taken == "pipe":
        os.mkfifo(place)
    else:
        target = {"link": desk.folder / "altro.pdf", "link nowhere": desk.folder / "manca", "link to a folder": desk.folder}
        place.symlink_to(target[taken])
    before = sorted(desk.folder.iterdir()), (desk.folder / "altro.pdf").read_bytes()

    result = desk.ask(True)

    assert "choose another" in result.error and "leads to" not in result.error
    assert str(tmp_path) not in result.error and desk.asked == []
    assert (sorted(desk.folder.iterdir()), (desk.folder / "altro.pdf").read_bytes()) == before


def test_a_long_name_taken_is_told_with_its_reason(desk):
    name = "relazione di marzo " * 11 + "fine"
    desk.create(name)
    error = desk.create(name).error
    assert "already there" in error and "nothing is replaced" in error and "relazione di marzo" in error


def test_a_name_the_disk_refuses(desk):
    result = desk.create("a" * 300)
    assert result.error and str(desk.folder) not in result.error and desk.created == []


def test_on_the_read_only_view(tmp_path):  # AC9
    desk = Desk(Workspace(tmp_path / "files", "anna").read_only())
    assert "only be read" in desk.create("relazioni/marzo").error
    assert not (tmp_path / "files").exists() and desk.created == []


def test_limits(desk, monkeypatch):
    with pytest.raises(ValueError, match="blank"):
        desk.make.resolve(markdown="  ", formato="pdf", nome="riepilogo")
    assert desk.create(markdown="  ").error
    assert "200,000" in desk.create(markdown="a" * 200_001).error
    assert not desk.folder.exists() and desk.created == []
    monkeypatch.setattr(documents, "typeset", lambda *args: b"drawn")
    assert desk.create(markdown="a" * 200_000).error is None


def test_a_drawing_that_fails(desk, monkeypatch):
    def fail(*args):
        raise NotDrawable("the document cannot be laid out")

    monkeypatch.setattr(documents, "typeset", fail)
    assert desk.create("relazioni/marzo").error == "the document cannot be laid out"
    assert not desk.folder.exists() and desk.created == []


def test_a_character_the_pdf_cannot_hold(desk):
    error = desk.create(markdown="Ciao 日").error
    assert "日" in error and "U+65E5" in error
    assert not desk.folder.exists()
    assert desk.create(formato="docx", markdown="Ciao 日").error is None
    assert "日" in text_of(desk.folder / "riepilogo.docx")


def test_never_a_source(tmp_path, monkeypatch):
    monkeypatch.setenv("IRIS_DOCS", str(tmp_path / "documenti"))
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / "data" / "files"))
    monkeypatch.setenv("IRIS_INDEX", str(tmp_path / "data" / "knowledge"))
    settings = load_settings()
    settings.docs_path.mkdir()
    (settings.docs_path / "orari.md").write_text("Apre alle 9.", encoding="utf-8")
    workspace = Workspace.for_user(settings.user, root=settings.files_path)
    assert Desk(workspace).create().error is None

    monkeypatch.setattr("iris.rag.ingest.embeddings_from_config", lambda settings: WordEmbeddings())
    assert main([]) == 0  # the whole documents folder, as the command indexes it
    index = DocumentIndex(settings.index_path, embedding_name(WordEmbeddings()))
    assert set(index.digests()) == {"orari.md"}

    reader = read_document.make(open_files(settings), Meter(ScriptedProvider([answer("x")]), "m"), "m")
    registry = build_registry(Store(), ContextArchive(), reader=reader)
    for path in ("riepilogo.pdf", "lavoro/riepilogo.pdf", str(workspace.folder / "riepilogo.pdf")):
        result = registry.execute(ToolCall("c", "read_document", json.dumps({"path": path})))
        assert result.error and not result.content


@pytest.mark.parametrize("files, docs", [("documenti/files", "documenti"), ("files", "files/local/lavoro")])
def test_never_a_source_when_the_folders_overlap(tmp_path, monkeypatch, capsys, files, docs):
    monkeypatch.setenv("IRIS_DOCS", str(tmp_path / docs))
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / files))
    monkeypatch.setenv("IRIS_INDEX", str(tmp_path / "knowledge"))
    settings = load_settings()
    for owner in (settings.user, "anna"):
        assert Desk(Workspace.for_user(owner, root=settings.files_path)).create().error is None
    created = Workspace.for_user(settings.user, root=settings.files_path).folder / "riepilogo.pdf"
    own = settings.docs_path / "orari.md"
    if docs == "documenti":
        own.write_text("Apre alle 9.", encoding="utf-8")

    monkeypatch.setattr("iris.rag.ingest.embeddings_from_config", lambda settings: WordEmbeddings())
    main([])
    main([str(created)])
    assert "created by IRIS" in capsys.readouterr().err
    index = DocumentIndex(settings.index_path, embedding_name(WordEmbeddings()))
    assert set(index.digests()) == ({"orari.md"} if own.exists() else set())
    assert "created by IRIS" in ingest([str(created)], index=index).errors[str(created)]

    with pytest.raises(Outside):
        open_files(settings).resolve(created.relative_to(settings.docs_path).as_posix())


@pytest.mark.parametrize("docs", ["data/documenti", "data"])
def test_a_folder_of_the_person_named_as_the_workspace_is_searched(tmp_path, monkeypatch, docs):
    """Only where IRIS created something is a folder `lavoro` its own, also when the files contain the documents."""
    monkeypatch.setenv("IRIS_DOCS", str(tmp_path / docs))
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / "data"))
    monkeypatch.setenv("IRIS_INDEX", str(tmp_path / "knowledge"))
    settings = load_settings()
    own = tmp_path / "data" / "documenti" / "lavoro" / "contratto.md"
    own.parent.mkdir(parents=True)
    own.write_text("Dura un anno.", encoding="utf-8")
    for owner in (settings.user, "anna"):
        assert Desk(Workspace.for_user(owner, root=settings.files_path)).create().error is None

    monkeypatch.setattr("iris.rag.ingest.embeddings_from_config", lambda settings: WordEmbeddings())
    assert main([]) == 0
    index = DocumentIndex(settings.index_path, embedding_name(WordEmbeddings()))
    source = own.relative_to(settings.docs_path).as_posix()
    assert set(index.digests()) == {source}
    assert open_files(settings).resolve(source) == own.resolve()


@pytest.mark.parametrize("link, created", [("local/lavoro", "IRIS"), ("local", "IRIS/lavoro")])
def test_never_a_source_when_the_workspace_is_a_link_into_the_documents(tmp_path, monkeypatch, link, created):
    monkeypatch.setenv("IRIS_DOCS", str(tmp_path / "documenti"))
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / "files"))
    monkeypatch.setenv("IRIS_INDEX", str(tmp_path / "knowledge"))
    monkeypatch.setenv("IRIS_USER", "local")
    settings = load_settings()
    (settings.docs_path / "IRIS").mkdir(parents=True)
    (settings.docs_path / "orari.md").write_text("Apre alle 9.", encoding="utf-8")
    place = settings.files_path / link
    place.parent.mkdir(parents=True)
    place.symlink_to(settings.docs_path / "IRIS")
    assert Desk(Workspace.for_user(settings.user, root=settings.files_path)).create().error is None
    assert (settings.docs_path / created / "riepilogo.pdf").is_file()

    monkeypatch.setattr("iris.rag.ingest.embeddings_from_config", lambda settings: WordEmbeddings())
    assert main([]) == 0
    index = DocumentIndex(settings.index_path, embedding_name(WordEmbeddings()))
    assert set(index.digests()) == {"orari.md"}
    with pytest.raises(Outside):
        open_files(settings).resolve(f"{created}/riepilogo.pdf")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The settings of a person whose only document is orari.md."""
    monkeypatch.setenv("IRIS_DOCS", str(tmp_path / "documenti"))
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / "files"))
    monkeypatch.setenv("IRIS_INDEX", str(tmp_path / "knowledge"))
    monkeypatch.setenv("IRIS_USER", "local")
    monkeypatch.setattr("iris.rag.ingest.embeddings_from_config", lambda settings: WordEmbeddings())
    settings = load_settings()
    settings.docs_path.mkdir()
    (settings.docs_path / "orari.md").write_text("Apre alle 9.", encoding="utf-8")
    return settings


def indexed(settings) -> set[str]:
    return set(DocumentIndex(settings.index_path, embedding_name(WordEmbeddings())).digests())


@pytest.mark.parametrize("place", [".", "documenti"])
def test_a_file_named_as_the_mark_that_iris_did_not_write_hides_nothing(home, tmp_path, place):
    (tmp_path / place / ".iris").write_text("the settings of another program", encoding="utf-8")
    assert main([]) == 0
    assert indexed(home) == {"orari.md"}
    assert open_files(home).resolve("orari.md") == (home.docs_path / "orari.md").resolve()


def test_a_folder_of_the_documents_that_is_a_workspace_is_told_and_the_index_stays(home, capsys):
    assert main([]) == 0
    (home.files_path / "local").mkdir(parents=True)
    (home.files_path / "local" / "lavoro").symlink_to(home.docs_path)
    assert Desk(Workspace.for_user("local", root=home.files_path)).create().error is None
    capsys.readouterr()

    assert main([]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert str(home.docs_path) in err and "where IRIS writes its documents" in err
    assert indexed(home) == {"orari.md"}


def test_a_replacement_that_cannot_be_drawn_is_not_asked_about(desk):
    desk.create()
    before = (desk.folder / "riepilogo.pdf").read_bytes()

    result = desk.ask(True, markdown="Ciao 日")

    assert "U+65E5" in result.error and desk.asked == []
    assert (desk.folder / "riepilogo.pdf").read_bytes() == before and len(desk.changes) == 1
