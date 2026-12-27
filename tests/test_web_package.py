from importlib.resources import files


def test_static_assets_are_packaged():
    static = files("iris.web") / "static"
    for name in ("index.html", "style.css", "app.js", "shell.js", "theme.js"):
        assert (static / name).is_file()


def test_fonts_are_packaged_with_their_licence():
    fonts = files("iris") / "fonts"
    for style in ("Sans", "Sans-Bold", "Sans-Oblique", "Sans-BoldOblique", "SansMono"):
        assert (fonts / f"DejaVu{style}.ttf").is_file()
    assert "Bitstream" in (fonts / "LICENSE").read_text(encoding="utf-8")
