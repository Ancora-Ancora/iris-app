import io
import json

import pytest
from PIL import Image

from iris.harness.images import BadImage, kind_of, open_image, prepare
from iris.harness.multimodal import build_content
from iris.harness.tokens import estimate, image_tokens, message_tokens
from iris.schemas.context import Message, as_provider_dict
from iris.schemas.media import ContentPart, MediaRef, text_of
from tests.draw_fixtures import MEDIA, all_files, jpeg, png, written


def image_part(name="a/appunti.png", width=1024, height=1024):
    return ContentPart("image", {"name": name, "mime_type": "image/png", "width": width, "height": height})


def opened(data):
    with Image.open(io.BytesIO(data)) as picture:
        picture.load()
        return picture


def test_the_text_of_a_content():
    assert text_of("x") == "x"
    assert text_of([ContentPart("text", "ciao"), image_part()]) == "ciao\n[image: appunti.png]"


def test_an_image_with_its_label_is_named_once():
    parts = [ContentPart("text", "ciao"), ContentPart("text", "[image: appunti.png]"), image_part()]
    assert text_of(parts) == "ciao\n[image: appunti.png]"


def test_two_images_with_the_same_label_are_both_named():
    label = ContentPart("text", "[image: appunti.png]")
    assert text_of([label, image_part(), label, image_part()]) == "[image: appunti.png]\n[image: appunti.png]"


def test_an_image_counts_by_its_size():
    assert image_tokens(1024, 1024) == 1229
    assert image_tokens(1, 1) == 2
    message = Message("user", [ContentPart("text", "a" * 30), image_part()])
    assert message_tokens(message) == 4 + estimate("a" * 30) + 1229


def test_a_photo_leaves_upright_small_and_without_its_place():
    picture = Image.new("RGB", (4000, 3000), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # turned on its side
    exif.get_ifd(0x8825)[1] = "N"  # a place
    exif[0x8825] = {1: "N", 2: (45.0, 4.0, 0.0)}
    data = written(picture, "JPEG", exif=exif)
    assert opened(data).getexif().get_ifd(0x8825)
    ready = prepare(data)
    copy = opened(ready.data)
    assert (ready.mime_type, ready.width, ready.height) == ("image/jpeg", 1536, 2048)
    assert copy.size == (1536, 2048)
    assert not copy.getexif() and "exif" not in copy.info
    assert prepare(data).data == ready.data


def test_the_hidden_data_of_a_png_do_not_leave():
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("Comment", "a secret")
    data = written(Image.new("RGB", (10, 10)), "PNG", pnginfo=info)
    ready = prepare(data)
    assert ready.mime_type == "image/png"
    assert b"secret" in data and b"secret" not in ready.data


def test_a_small_image_is_not_made_larger():
    ready = prepare(png(Image.new("RGB", (30, 20))))
    assert (ready.width, ready.height) == (30, 20)


def palette():
    picture = Image.new("P", (20, 20), 1)
    picture.putpalette([255, 0, 0, 0, 255, 0])
    return written(picture, "PNG", transparency=1)


def animated():
    frames = [Image.new("RGB", (20, 20), colour) for colour in ("red", "blue")]
    return written(frames[0], "WEBP", save_all=True, append_images=frames[1:], lossless=True)


@pytest.mark.parametrize(
    "data",
    [
        palette(),
        jpeg(Image.new("CMYK", (20, 20))),
        animated(),
        png(Image.new("RGB", (1, 1))),
        png(Image.new("I;16", (20, 20))),
        png(Image.new("1", (20, 20))),
        png(Image.new("LA", (20, 20))),
    ],
    ids=["palette", "cmyk", "animated", "one pixel", "16 bits", "black and white", "grey with alpha"],
)
def test_unusual_images_become_ordinary_ones(data):
    ready = prepare(data)
    copy = opened(ready.data)
    assert copy.mode in ("RGB", "RGBA")
    assert getattr(copy, "n_frames", 1) == 1
    assert ready.mime_type in ("image/png", "image/jpeg")


def test_what_is_not_an_image_is_refused(monkeypatch):
    whole = (MEDIA / "appunti.png").read_bytes()
    photo = jpeg(Image.effect_noise((300, 300), 50).convert("RGB"))
    for data in (whole[: len(whole) // 2], photo[: len(photo) // 2], b"ciao", b"", whole[:20]):
        with pytest.raises(BadImage):
            prepare(data)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # a small file may open into an enormous image
    with pytest.raises(BadImage, match="too large"):
        prepare(whole)


def test_a_file_is_known_by_its_first_bytes():
    kinds = {name: kind_of(data) for name, data in all_files().items()}
    assert kinds["appunti.png"] == "image/png" and kinds["scansione.pdf"] == "application/pdf"
    assert kind_of(jpeg(Image.new("RGB", (5, 5)))) == "image/jpeg"
    assert kind_of(animated()) == "image/webp"
    for data in (b"", b"ciao", b"RIFF1234WAVE", b"\x00\x00\x00\x18ftypheic"):
        assert kind_of(data) is None


def test_a_request_holds_the_bytes_of_the_image():
    path = str(MEDIA / "appunti.png")
    message = Message("user", build_content("Che cosa devo fare?", [MediaRef(path, "image/png")]))
    assert [p.kind for p in message.content] == ["text", "text", "image"]
    assert "data" not in message.content[2].payload
    sent = as_provider_dict(message)
    words, label, image = sent["content"]
    assert words == {"type": "text", "text": "Che cosa devo fare?"}
    assert label == {"type": "text", "text": "[image: appunti.png]"}
    assert (image["type"], image["mime_type"]) == ("image", "image/png")
    assert image["data"] == open_image(path).data


def test_an_image_no_longer_there_is_told():
    message = Message("user", [ContentPart("text", "ciao"), image_part("appunti.png")])
    sent = as_provider_dict(message, images=lambda name: None)
    assert sent["content"][1] == {"type": "text", "text": "[image: appunti.png is no longer there]"}
    assert open_image("/nowhere/appunti.png") is None


def test_a_text_is_sent_as_before():
    assert as_provider_dict(Message("user", "ciao")) == {"role": "user", "content": "ciao"}


def test_an_image_that_cannot_be_read_is_an_error_of_the_content(tmp_path):
    (tmp_path / "a.png").write_bytes(b"ciao")
    with pytest.raises(BadImage):
        build_content("x", [MediaRef(str(tmp_path / "a.png"), "image/png")])


def test_the_fixtures_are_the_ones_the_script_draws():
    files = all_files()
    for name in ("lineare.pdf", "tabella.pdf", "senza-bordi.pdf"):  # no picture inside, whose bytes depend on pillow
        assert (MEDIA / name).read_bytes() == files[name]
    assert {p.name for p in MEDIA.iterdir()} == {*files, "expected.json"}
    assert json.loads((MEDIA / "expected.json").read_text(encoding="utf-8"))["rows"]["Sud"] == ["80", "95", "110"]
