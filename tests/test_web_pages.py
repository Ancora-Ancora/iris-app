"""The pages of the real searches, under an answer and at the terminal."""

import io
import json
from dataclasses import replace

import pytest

from iris import agent_hello, chat
from iris.harness import gateway
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.live_conversation import LiveConversation
from iris.providers import openai_web_search
from iris.real.pages import WebPage, page_lines, web_pages
from iris.real.web_search import Found, Passage, make
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import Turn
from iris.schemas.tools import ToolResult
from iris.web.view import page
from tests.fakes import Answering
from tests.modes import a_mode

A = {"title": "Orari", "url": "https://comune.example.it/orari", "text": "Apre alle 9."}
B = {"title": "News", "url": "http://news.example.org/b?x=1", "text": "Chiude."}


def turn(*outcomes, tool="search_web"):
    asked = [ToolCall(str(i), tool, "{}") for i in range(len(outcomes))]
    results = [ToolResult(str(i), o if isinstance(o, str) else json.dumps(o)) for i, o in enumerate(outcomes)]
    return Turn(1, asked, results, None)


def real(*results):
    return {"simulated": False, "results": list(results)}


def test_each_page_once_in_order():
    turns = [turn(real(A, B)), turn(real({**A, "title": "Altro"}))]
    assert web_pages(turns) == [WebPage("Orari", A["url"]), WebPage("News", B["url"])]
    assert [p.site for p in web_pages(turns)] == ["comune.example.it", "news.example.org"]


@pytest.mark.parametrize(
    "outcome",
    [
        {"simulated": True, "results": [A]}, {"results": [A]}, real(), "", "not json", "[]", "null",
        {"simulated": False, "results": None}, {"simulated": False}, real("x"), real({"title": "senza"}),
        real({**A, "url": "javascript:alert(1)"}), real({**A, "url": "JAVASCRIPT:alert(1)"}),
        real({**A, "url": "data:text/html,x"}), real({**A, "url": "//x.it"}), real({**A, "url": 3}),
        real({**A, "url": "https://x.it/\u202egpj"}), real({**A, "url": "http://[x"}), real({**A, "url": "https:\\\\x"}),
    ],
)  # fmt: skip
def test_what_is_not_a_page_of_the_web(outcome):
    assert web_pages([turn(outcome)]) == []


def test_other_tools_and_failures_have_no_pages():
    assert web_pages([turn(real(A), tool="recall")]) == []
    failed = turn(real(A))
    failed.results[0] = replace(failed.results[0], error="no")
    assert web_pages([failed]) == []


def test_at_the_terminal():
    assert page_lines([turn(real({**A, "title": "Due\nrighe"}))]) == [f"[web: Due righe: {A['url']}]"]
    assert page_lines([turn(real({**A, "title": " "}))]) == [f"[web: {A['url']}: {A['url']}]"]


class Service:
    model = "m"

    def __init__(self, *_):
        pass

    def search(self, query):
        return Found((Passage(**A), Passage(**B)), Usage(1, 1), 0)


STEPS = [calls(("search_web", {"query": "orari"})), answer("Apre alle 9."), answer("Prego.")]


def test_in_the_page_under_its_own_answer_only():
    spawn = Answering()
    live = spawn.live = LiveConversation(
        ScriptedProvider(STEPS), a_mode("IRIS"), policy=ContextPolicy(), controller=TurnController(8),
        web=lambda meter: make(Service(), meter), spawn=spawn,
    )  # fmt: skip
    for request in ("Quando apre?", "Grazie"):
        live.ask(live.state().id, request)
    first, second = page(live.state())["exchanges"]
    assert first["pages"] == [
        {"title": "Orari", "site": "comune.example.it", "url": A["url"]},
        {"title": "News", "site": "news.example.org", "url": B["url"]},
    ]
    assert second["pages"] == [] and first["sources"] == []


@pytest.fixture
def real_search(monkeypatch, registry_snapshot):
    monkeypatch.setattr(openai_web_search, "OpenAIWebSearch", Service)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("IRIS_PROVIDER", "script")
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    gateway.register_provider("script", lambda settings: ScriptedProvider(STEPS))


def test_agent_hello_prints_them(real_search, capsys):
    assert agent_hello.main(["Quando apre?"]) == 0
    seen = capsys.readouterr()
    assert f"[web: Orari: {A['url']}]\n[web: News: {B['url']}]\n" in seen.err and "[web" not in seen.out


def test_chat_prints_those_of_the_last_request(real_search, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("Quando apre?\nGrazie\n"))
    assert chat.main([]) == 0
    seen = capsys.readouterr()
    assert seen.err.count("[web: Orari") == 1 and "[web" not in seen.out
