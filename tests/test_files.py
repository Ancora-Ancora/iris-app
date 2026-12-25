import re
import stat
from pathlib import Path

import pytest
from PIL import Image

from iris.config import PROJECT_ROOT, load_settings
from iris.files import Files, NotAttachable, Outside, open_files
from iris.rag.citations import check
from iris.schemas.media import text_of
from tests.draw_fixtures import MEDIA, pdf, png, prose

NOTES = (MEDIA / "appunti.png").read_bytes()
SHEET = (MEDIA / "tabella.pdf").read_bytes()


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "sub" / "nota.md").write_text("ciao")
    return tmp_path / "docs"


@pytest.fixture
def files(tmp_path, docs):
    return Files(tmp_path / "files", "anna", docs)


def kept(tmp_path):
    return sorted(str(p.relative_to(tmp_path / "files")) for p in (tmp_path / "files").rglob("*") if p.is_file())


def test_another_file_with_the_same_name_replaces_nothing(files, tmp_path):
    other = png(Image.new("RGB", (5, 5)))
    assert files.attach("appunti.png", NOTES) == "appunti.png"
    assert files.attach("appunti.png", other) == "appunti-2.png"
    assert files.attach("appunti.png", png(Image.new("RGB", (6, 5)))) == "appunti-3.png"
    assert files.attach("appunti.png", NOTES) == "appunti.png"
    assert files.attach("copia.png", other) == "appunti-2.png"  # the same content is kept once
    assert kept(tmp_path) == ["anna/allegati/appunti-2.png", "anna/allegati/appunti-3.png", "anna/allegati/appunti.png"]
    assert (tmp_path / "files/anna/allegati/appunti.png").read_bytes() == NOTES


@pytest.mark.parametrize(
    ("given", "name"),
    [
        ("../../fuori.png", "fuori.png"),
        (r"C:\foto\fuori.png", "fuori.png"),
        ("/etc/x.png", "x.png"),
        ("appunti (1).png", "appunti (1).png"),
        ("verità #2.png", "verità #2.png"),
        ("FOTO.PNG", "FOTO.PNG"),
        ("a\u202eb\nc.png", "a b c.png"),
        ("", "allegato.png"),
        ("..", "allegato.png"),
        (".nascosto.png", "nascosto.png"),
        ("foto.txt", "foto.txt.png"),
        ("foto", "foto.png"),
        ("è" * 300 + ".png", None),
    ],
)
def test_the_name_kept_is_one_that_can_be_used(files, tmp_path, given, name):
    now = files.attach(given, NOTES)
    assert name is None or now == name
    assert (tmp_path / "files/anna/allegati" / now).is_file()
    assert files.resolve(f"allegati/{now}").read_bytes() == NOTES
    assert files.image(now) is not None


def test_each_owner_has_a_folder_inside_the_root(tmp_path):
    root = tmp_path / "files"
    owners = ["anna", "../anna", ".", "..", "a/b", "a.b", "è", ""]
    for owner in owners:
        Files(root, owner).attach("x.png", NOTES)
    folders = sorted(p.name for p in root.iterdir())
    assert len(folders) == len(owners) and {"anna", "a.b"} <= set(folders)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["files"]
    assert all((root / name / "allegati" / "x.png").is_file() for name in folders)


def test_only_the_owner_of_the_computer_can_read_them(files, tmp_path):
    files.attach("x.png", NOTES)
    folder = tmp_path / "files/anna/allegati"
    assert stat.S_IMODE((tmp_path / "files").stat().st_mode) == 0o700
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE((folder / "x.png").stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("name", "data", "code", "why"),
    [
        ("foto.png", b"solo testo", "type", "PNG"),
        ("foto.heic", b"\x00\x00\x00\x18ftypheic" + b"0" * 50, "type", "PNG"),
        ("foto.png", b"", "type", "PNG"),
        ("foto.png", NOTES[: len(NOTES) // 2], "type", "damaged"),
        ("scheda.pdf", SHEET[: len(SHEET) // 2], "type", "damaged"),
        ("scheda.pdf", pdf([prose(["x"])], locked=True), "type", "password"),
        ("grande.png", NOTES + b"0" * (20_000_001 - len(NOTES)), "size", "20 MB"),
    ],
    ids=["text", "heic", "empty", "half image", "half pdf", "password", "large"],
)
def test_what_cannot_be_attached_leaves_nothing(files, tmp_path, name, data, code, why):
    with pytest.raises(NotAttachable, match=why) as refused:
        files.attach(name, data)
    assert refused.value.code == code
    assert not (tmp_path / "files").exists() or kept(tmp_path) == []


def test_a_file_of_this_computer(files, tmp_path):
    (tmp_path / "mie.png").write_bytes(NOTES)
    assert files.attach_file(str(tmp_path / "mie.png")) == "mie.png"
    with pytest.raises(NotAttachable, match="nowhere.png") as refused:
        files.attach_file("/nowhere.png")
    assert refused.value.code == "missing"
    with pytest.raises(NotAttachable):
        files.attach_file(str(tmp_path))
    assert (tmp_path / "mie.png").read_bytes() == NOTES


def test_what_a_path_may_reach(files, tmp_path, docs):
    files.attach("appunti.png", NOTES)
    Files(tmp_path / "files", "bruno").attach("sua.png", png(Image.new("RGB", (9, 9))))
    (tmp_path / "segreto.md").write_text("no")
    (docs / "link.md").symlink_to(tmp_path / "segreto.md")
    (docs / "cartella").symlink_to(tmp_path)
    (docs / ".env").write_text("KEY=1")
    for path in (
        str(tmp_path / "segreto.md"),
        "../segreto.md",
        "sub/../../segreto.md",
        "link.md",
        "cartella/segreto.md",
        "allegati/../../bruno/allegati/sua.png",
        "../files/bruno/allegati/sua.png",
        ".env",
        "~/x.md",
        "",
        "allegati",
        "a\x00b",
    ):
        with pytest.raises(Outside):
            files.resolve(path)
    assert files.resolve("sub/nota.md").read_text() == "ciao"
    assert files.resolve("allegati/appunti.png").read_bytes() == NOTES
    assert files.resolve("appunti.png").read_bytes() == NOTES  # as its citations name it
    assert files.source(files.resolve("allegati/appunti.png")) == "appunti.png"
    assert files.source(files.resolve("sub/nota.md")) == "sub/nota.md"


def test_a_document_that_is_not_there_is_inside_all_the_same(files):
    assert not files.resolve("sub/manca.md").exists()


def test_the_image_to_send(files, tmp_path):
    files.attach("appunti.png", NOTES)
    first = files.image("appunti.png")
    assert first.width == 900 and files.image("appunti.png").data == first.data
    (tmp_path / "files/anna/allegati/appunti.png").unlink()
    assert files.image("appunti.png") is None
    assert files.image("../../bruno/allegati/x.png") is None


def test_the_content_of_a_request(files):
    files.attach("appunti.png", NOTES)
    files.attach("scheda tecnica.pdf", SHEET)
    assert files.content("ciao", []) == "ciao"
    line = '[attached: scheda tecnica.pdf; read it with read_document, path "allegati/scheda tecnica.pdf"]'
    assert files.content("ciao", ["scheda tecnica.pdf"]) == f"ciao\n\n{line}"
    parts = files.content("ciao", ["scheda tecnica.pdf", "appunti.png"])
    assert [p.kind for p in parts] == ["text", "text", "image"]
    assert parts[2].payload["name"] == "appunti.png"
    assert text_of(parts) == f"ciao\n\n{line}\n[image: appunti.png]"


def test_a_request_takes_four_files_that_are_there(files):
    for refused, code in ((["manca.png"], "missing"), (["../x.png"], "missing"), (["a.png"] * 5, "count")):
        with pytest.raises(NotAttachable) as error:
            files.content("ciao", refused)
        assert error.value.code == code


def test_the_folders_are_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("IRIS_FILES", str(tmp_path / "miei"))
    monkeypatch.setenv("IRIS_READINGS", str(tmp_path / "letti"))
    monkeypatch.setenv("IRIS_USER", "anna")
    settings = load_settings()
    assert settings.readings_path == tmp_path / "letti"
    open_files(settings).attach("x.png", NOTES)
    assert (tmp_path / "miei/anna/allegati/x.png").is_file()
    monkeypatch.delenv("IRIS_FILES")
    monkeypatch.delenv("IRIS_READINGS")
    settings = load_settings()
    assert settings.files_path == PROJECT_ROOT / "data" / "files"
    assert settings.readings_path == PROJECT_ROOT / "data" / "readings"
    assert "/data/" in (PROJECT_ROOT / ".gitignore").read_text().split()


def test_a_link_that_leads_nowhere_blocks_nothing(tmp_path):
    files = Files(tmp_path / "files", "anna")
    files.attach("a.png", (MEDIA / "appunti.png").read_bytes())
    (kept,) = (tmp_path / "files").rglob("a.png")
    (kept.parent / "rotto.png").symlink_to(tmp_path / "manca")
    assert files.attach("b.png", (MEDIA / "tabella.png").read_bytes()) == "b.png"


def test_a_document_named_as_an_attachment_is_told_not_opened(files, docs):
    (docs / "vendite.md").write_text("Sud 95")
    for asked, path in (("allegati/vendite.md", "vendite.md"), ("allegati/sub/nota.md", "sub/nota.md")):
        with pytest.raises(Outside, match=f'no attachment .* "{path}"'):
            files.resolve(asked)
        assert files.resolve(path).is_file()


def test_a_deleted_attachment_is_not_the_document_of_the_same_name(files, tmp_path, docs):
    files.attach("appunti.png", NOTES)
    (docs / "appunti.png").write_bytes(b"another")
    assert files.resolve("allegati/appunti.png").read_bytes() == NOTES
    (tmp_path / "files/anna/allegati/appunti.png").unlink()
    with pytest.raises(Outside, match="no attachment"):
        files.resolve("allegati/appunti.png")


@pytest.mark.parametrize("path", ["a" * 300 + ".pdf", "allegati/" + "a" * 300 + ".pdf"])
def test_a_name_too_long_leads_to_nothing(files, path):
    with pytest.raises(Outside):
        files.resolve(path)


def test_the_request_says_how_to_keep_what_an_image_holds(files):
    files.attach("appunti.png", NOTES)
    files.attach("altra.png", png(Image.new("RGB", (5, 5))))
    content = files.content("Salva le attività", ["appunti.png", "altra.png"])
    asked, *labels = [p.payload for p in content if p.kind == "text"]
    assert asked == "Salva le attività"
    for name, label in zip(("appunti.png", "altra.png"), labels, strict=True):
        assert label.startswith(f"[image: {name}; ") and "one reminder for each thing to do" in label
        form = re.search(r'ends with "(.+)"]$', label)[1]
        assert name in form and check(f"Promemoria: «Chiamare Marta» {form}", {}) == []  # it is not a citation
    assert text_of(content) == "Salva le attività\n[image: appunti.png]\n[image: altra.png]"  # said to the model only
