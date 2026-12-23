"""Live run of the memory by meaning, with the real embeddings.

Run with `python -m pytest -m live tests/live/test_live_meaning.py -s`. Outcomes go to docs/live-runs.md.
"""

import pytest

from iris.config import load_settings
from iris.kept import open_kept
from iris.schemas.memory import MemoryEntry

pytestmark = pytest.mark.live


def test_found_without_a_word_in_common(capsys):
    settings = load_settings()
    if settings.embedding_key is None:
        pytest.skip("no OpenAI key")
    memory = open_kept(settings).memory
    memory.remember(MemoryEntry(content="L'utente vive a Valencia.", kind="detail", source="live"))
    found = memory.recall("città o località in cui vivo")
    with capsys.disabled():
        print(f"\n{settings.embedding_model}: {[(e.content, round(e.relevance, 2)) for e in found]}")
    assert [e.content for e in found] == ["L'utente vive a Valencia."]
