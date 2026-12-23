from importlib.resources import files


def test_static_assets_are_packaged():
    static = files("iris.web") / "static"
    for name in ("index.html", "style.css", "app.js", "shell.js", "theme.js"):
        assert (static / name).is_file()
