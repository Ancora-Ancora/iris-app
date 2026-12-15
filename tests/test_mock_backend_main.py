from iris.mock_backend import __main__ as demo
from iris.mock_backend.store import Store


def test_identical(capsys):
    assert demo.main() == 0
    out = capsys.readouterr().out
    assert out.rstrip("\n").splitlines()[-1] == "Identical results: True"
    assert "note-3" in out
    assert "reminder-4" in out


def test_difference_is_reported(monkeypatch, capsys):
    original = Store.reset
    calls = []

    def reset_once(self):
        # Works for the constructor's call, then does nothing: the second run starts dirty.
        if not calls:
            calls.append(1)
            original(self)

    monkeypatch.setattr(Store, "reset", reset_once)
    assert demo.main() == 1
    assert "Identical results: False" in capsys.readouterr().out
