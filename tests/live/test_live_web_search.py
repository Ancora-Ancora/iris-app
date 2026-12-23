"""Live run of the real web search. It costs money: a fee for each search, and the tokens.

Run with `python -m pytest -m live tests/live/test_live_web_search.py -s`. Outcomes go to docs/live-runs.md.
"""

import re

import pytest

from iris import agent_hello
from iris.config import load_settings

pytestmark = pytest.mark.live

QUESTION = "Cerca sul web l'ultima versione stabile di Python e dimmi dove l'hai letto, con l'indirizzo."


def test_a_recent_fact_with_its_address(monkeypatch, capsys):
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    settings = load_settings()
    if settings.api_key is None or settings.embedding_key is None:
        pytest.skip("no credentials")
    assert agent_hello.main(["--nega", QUESTION]) == 0
    seen = capsys.readouterr()
    addresses = re.findall(r"^\[web: .*: (\S+)\]$", seen.err, re.MULTILINE)
    with capsys.disabled():
        print(f"\n{settings.model}: {QUESTION}\npages: {addresses}\nanswer: {seen.out}")
    assert any(address in seen.out for address in addresses)
