"""Live run of the memory: what is told in one program is known in the next.

Run with `python -m pytest -m live tests/live/test_live_memory.py -s`. Outcomes go to
docs/live-runs.md. The memory is a new temporary file (see tests/conftest.py).
"""

import os
from pathlib import Path

import pytest

from iris import agent_hello
from iris.config import PROJECT_ROOT
from iris.harness.database import Database
from iris.harness.memory import MemoryStore
from tests.live.credentials import PROVIDERS, has_credentials

pytestmark = pytest.mark.live


@pytest.mark.parametrize("provider", PROVIDERS)
def test_told_in_one_program_known_in_the_next(provider, monkeypatch, capsys):
    if not has_credentials(provider, os.environ, PROJECT_ROOT / ".env", Path.home()):
        pytest.skip(f"no credentials for {provider}")
    monkeypatch.setenv("IRIS_PROVIDER", provider)
    monkeypatch.setenv("IRIS_USER", "local")
    assert agent_hello.main(["--nega", "Vivo a Valencia e sono vegana. Come si cuoce il riso?"]) == 0
    profile = "\n".join(MemoryStore(Database(Path(os.environ["IRIS_DB"]))).profile_lines())
    assert agent_hello.main(["--nega", "Cosa mi consigli di cucinare stasera?"]) == 0
    out = capsys.readouterr().out
    with capsys.disabled():
        print(f"\n{provider}: profile after the first program:\n{profile}\nanswers:\n{out}")
    assert "Valencia" in profile and "vegan" in profile.lower()
