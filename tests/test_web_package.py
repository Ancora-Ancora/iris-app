from importlib.resources import files


def test_static_assets_are_packaged():
    static = files("iris.web") / "static"
    assert (static / "index.html").is_file()
    font = static / "fonts" / "SchibstedGrotesk.ttf"
    assert font.read_bytes().startswith(b"\x00\x01\x00\x00")
    licence = static / "fonts" / "OFL.txt"
    assert "SIL OPEN FONT LICENSE" in licence.read_text(encoding="utf-8")
