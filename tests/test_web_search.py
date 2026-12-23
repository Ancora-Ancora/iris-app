"""The real web search on an injected transport: no network."""

import io
import json
import time
from decimal import Decimal
from types import SimpleNamespace

import openai
import pytest

from iris import agent_hello, chat, demo_strumenti, tools_hello
from iris.config import ConfigError, load_settings
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.budget import Meter, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.mock_backend.store import Store
from iris.providers.openai_web_search import FEE, OpenAIWebSearch
from iris.real.web_search import Found, Passage, WebSearchError, make, web_search
from iris.runtime import verification
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Price, ToolCall, Usage
from iris.schemas.run import StopReason
from iris.tools import build_registry, search_web
from iris.web import __main__ as web_command
from tests.fakes import FakeProvider

A = Passage("Orari", "https://comune.example.it/orari", "La biblioteca apre alle 9.")
B = Passage("Notizie", "https://news.example.org/b", "Domani è chiusa.")
PRICES = {"m": Price(Decimal(1), Decimal(2))}


class Transport:
    model = "m"

    def __init__(self, found=None, error=None):
        self.found, self.error, self.asked = found, error, []

    def search(self, query):
        self.asked.append(query)
        if self.error:
            raise self.error
        return self.found


def found(*passages, usage=Usage(1000, 100), fee=Decimal("0.02"), problem=None):
    return Found(passages, usage, fee, problem)


def ask(transport, budget=None):
    meter = Meter(FakeProvider(), "m")
    meter.budget = budget or RunBudget()
    registry = build_registry(Store(), web=make(transport, meter))
    return registry.execute(ToolCall("1", "search_web", '{"query": "orari biblioteca"}'))


def test_the_same_declaration():
    spec, _ = make(Transport(), Meter(FakeProvider(), "m"))
    assert (spec.name, spec.parameters, spec.risk) == (
        search_web.SPEC.name, search_web.SPEC.parameters, search_web.SPEC.risk
    )  # fmt: skip
    assert "simulated" not in spec.description


def test_pages_in_the_form_of_the_simulated_ones():
    transport = Transport(found(A, B))
    data = json.loads(ask(transport).content)
    assert transport.asked == ["orari biblioteca"]
    assert data["simulated"] is False
    simulated = json.loads(search_web.make(Store())("risotto"))
    assert [set(r) for r in data["results"]] == [set(simulated["results"][0])] * 2
    assert data["results"][0] == {"title": A.title, "url": A.url, "text": A.text}


def test_nothing_found_is_said():
    data = json.loads(ask(Transport(found())).content)
    assert data["results"] == [] and data["simulated"] is False
    assert "No source was found" in data["note"] and "do not" in data["note"]


def test_a_failure_is_not_an_empty_outcome():
    result = ask(Transport(error=WebSearchError("the web could not be searched: APITimeoutError")))
    assert result.content == "" and "APITimeoutError" in result.error


# the budget


def test_tokens_and_fees_are_charged():
    budget = RunBudget(prices=PRICES)
    ask(Transport(found(A)), budget)
    assert budget.snapshot().cost_used == Decimal("0.0212") and budget.snapshot().tokens_used == 1100


def test_with_the_budget_used_up_nothing_is_sent():
    budget = RunBudget(max_tokens=10)
    budget.charge(Usage(10, 0), "m")
    transport = Transport(found(A))
    assert "spending limit" in ask(transport, budget).error and transport.asked == []


def test_a_limit_reached_by_the_fee_keeps_the_result():
    budget = RunBudget(max_cost=Decimal("0.02"), prices=PRICES)
    assert json.loads(ask(Transport(found(A)), budget).content)["results"]
    assert budget.snapshot().exhausted == "cost" and "spending limit" in budget.refusal("m")


def test_a_cost_already_unknown_stays_unknown():
    budget = RunBudget(prices=PRICES)
    budget.charge(Usage(1, 1), "other")
    ask(Transport(found(A)), budget)
    assert budget.snapshot().cost_used is None


def test_with_a_limit_in_money_a_search_model_without_a_price_is_not_asked():
    budget = RunBudget(max_cost=Decimal(1), prices={"other": PRICES["m"]})
    transport = Transport(found(A))
    assert "IRIS_PRICES" in ask(transport, budget).error and transport.asked == []


def test_the_run_stops_after_the_search_that_reaches_the_limit():
    provider = ScriptedProvider([calls(("search_web", {"query": "orari"})), answer("mai")])
    meter = Meter(provider, "m")
    registry = build_registry(Store(), web=make(Transport(found(A)), meter))
    context = ContextManager("IRIS", ContextPolicy(), ContextArchive(), complete=meter.complete, risk=registry.risk)
    loop = AgentLoop(provider, registry, ApprovalGate(registry, deny_all), context, model="m")
    loop.budget = meter.budget = RunBudget(max_cost=Decimal("0.02"), prices=PRICES)
    run = loop.run("Quando apre?")
    assert run.stop_reason is StopReason.MAX_COST and len(run.turns) == 1
    assert A.url in run.turns[0].results[0].content


def test_what_a_failed_search_spent_is_charged():
    budget = RunBudget(prices=PRICES)
    assert "cut short" in ask(Transport(found(problem="the search was cut short")), budget).error
    assert budget.snapshot().tokens_used == 1100


# the transport of OpenAI


def cited(text, *marks, status="completed", searches=1):
    """A response whose text holds each mark, tied to its address."""
    notes = []
    at = 0
    for mark, title, url in marks:
        at = text.index(mark, at)
        notes.append(SimpleNamespace(type="url_citation", start_index=at, end_index=at + len(mark), title=title, url=url))
        at += len(mark)
    calls = [SimpleNamespace(type="web_search_call", action=SimpleNamespace(type="search"))] * searches
    opened = SimpleNamespace(type="web_search_call", action=SimpleNamespace(type="open_page"))
    part = SimpleNamespace(type="output_text", text=text, annotations=notes)
    message = SimpleNamespace(type="message", content=[part])
    return SimpleNamespace(
        status=status, usage=SimpleNamespace(input_tokens=30, output_tokens=7), output=[*calls, opened, message]
    )


def searched(monkeypatch, answer, provider="openai"):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("IRIS_PROVIDER", provider)
    asked = []

    def create(**request):
        asked.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    service = OpenAIWebSearch(load_settings(), client)
    result = service.search("orari")
    assert all(request["model"] == service.model for request in asked)
    return result, asked


def test_each_statement_with_its_address(monkeypatch):
    text = "Ecco quello che ho trovato.\n\n- Apre alle **9**. ([comune](u1)) Chiude alle 19. ([news](u2))\nForse domani piove."
    marks = (("([comune](u1))", "Comune", A.url), ("([news](u2))", "News", B.url))
    line = "Apre alle **9**. Chiude alle 19."
    result, _ = searched(monkeypatch, cited(text, *marks))
    assert result.passages == (Passage("Comune", A.url, line), Passage("News", B.url, line))


def test_two_addresses_for_one_statement_and_one_address_twice(monkeypatch):
    text = "Apre alle 9. [1][2] Chiude alle 19. [1]"
    marks = (("[1]", "Comune", A.url), ("[2]", "News", B.url), ("[1]", "Comune", f"{A.url}?utm_source=openai"))
    result, _ = searched(monkeypatch, cited(text, *marks))
    assert [(p.url, p.text) for p in result.passages] == [
        (A.url, "Apre alle 9. Chiude alle 19."), (B.url, "Apre alle 9. Chiude alle 19.")
    ]  # fmt: skip


def test_a_mark_that_is_the_statement_itself(monkeypatch):
    result, _ = searched(monkeypatch, cited("[Apre alle 9](https://x.it)", ("[Apre alle 9](https://x.it)", "", "https://x.it/a")))
    assert result.passages == (Passage("x.it", "https://x.it/a", "Apre alle 9"),)


@pytest.mark.parametrize("url", ["javascript:alert(1)", "file:///etc/passwd", "https://", "", None, "https://a b", "http://[x"])
def test_an_address_that_is_not_of_the_web_is_left_out(monkeypatch, url):
    result, _ = searched(monkeypatch, cited("Uno. [1]", ("[1]", "T", url)))
    assert result.passages == ()


def test_text_without_an_address_is_left_out(monkeypatch):
    assert searched(monkeypatch, cited("Apre alle 9."))[0].passages == ()


def test_what_is_asked_and_what_it_costs(monkeypatch):
    result, [request] = searched(monkeypatch, cited("Uno.", searches=2))
    assert request["input"] == "orari" and request["store"] is False and request["tool_choice"] == "required"
    [tool] = request["tools"]
    assert tool["type"] == "web_search" and tool["user_location"] == {"type": "approximate"}  # else the United States
    assert request["model"] == load_settings().model
    assert result.usage == Usage(30, 7) and result.fee == 2 * FEE  # a page opened is not a search


def test_with_another_provider_the_model_is_of_openai(monkeypatch):
    assert searched(monkeypatch, cited("Uno."), "anthropic")[1][0]["model"].startswith("gpt-")


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled"])
def test_an_answer_cut_short_is_a_problem(monkeypatch, status):
    result, _ = searched(monkeypatch, cited("Uno. [1]", ("[1]", "T", A.url), status=status))
    assert result.problem and result.usage == Usage(30, 7)


def test_an_error_of_the_service_does_not_repeat_its_text(monkeypatch):
    with pytest.raises(WebSearchError) as error:
        searched(monkeypatch, openai.OpenAIError("secret orari"))
    assert "secret" not in str(error.value) and "OpenAIError" in str(error.value)


# the configuration


def test_simulated_unless_asked(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert load_settings().web_search == "simulated" and web_search(load_settings()) is None


def test_real_when_asked(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    spec, _ = web_search(load_settings())(Meter(FakeProvider(), "m"))
    assert spec.name == "search_web" and "simulated" not in spec.description


def test_a_value_not_known(monkeypatch):
    monkeypatch.setenv("IRIS_WEB_SEARCH", "google")
    with pytest.raises(ConfigError, match="IRIS_WEB_SEARCH"):
        load_settings()


@pytest.mark.parametrize("main", [agent_hello.main, tools_hello.main])
def test_real_without_a_key(monkeypatch, capsys, fake_provider, main):
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    assert main(["ciao"]) == 1
    err = capsys.readouterr().err
    assert "OPENAI_API_KEY" in err and "IRIS_WEB_SEARCH" in err and fake_provider.calls == []


@pytest.mark.parametrize("main", [agent_hello.main, tools_hello.main])
def test_the_commands_offer_the_one_of_the_configuration(monkeypatch, fake_provider, main):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    fake_provider.response = LLMResponse("Ciao", [], Usage(1, 1), "stop")

    def described():
        assert main(["ciao"]) == 0
        return next(t["description"] for t in fake_provider.tools_seen[-1] if t["name"] == "search_web")

    assert "simulated" in described()
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    assert "simulated" not in described()


# where the service puts its addresses


def read(monkeypatch, text, *marks):
    result, _ = searched(monkeypatch, cited(text, *marks))
    return {p.url.removeprefix("https://").removesuffix(".it"): p.text for p in result.passages}


def marked(*names):
    """Marks written `[name](url)`, each of its own address."""
    return [(f"[{label}](https://{to}.it)", label, f"https://{to}.it") for label, to in names]


@pytest.mark.parametrize(
    "text,names,expected",
    [
        ("Apre alle 9. ([a](https://a.it))\n- [Chiude alle 19](https://b.it)", [("a", "a"), ("Chiude alle 19", "b")],
         {"a": "Apre alle 9.", "b": "Chiude alle 19"}),
        ("[Apre alle 9](https://a.it)\n[Chiude alle 19](https://b.it)", [("Apre alle 9", "a"), ("Chiude alle 19", "b")],
         {"a": "Apre alle 9", "b": "Chiude alle 19"}),
        ("- [Comune](https://a.it): apre alle 9\n- **[News](https://b.it)**: chiude alle 19", [("Comune", "a"), ("News", "b")],
         {"a": "Comune: apre alle 9", "b": "**News**: chiude alle 19"}),
        ("[Uno](https://a.it) e poi\n[Due](https://b.it)\n[Tre](https://c.it)", [("Uno", "a"), ("Due", "b"), ("Tre", "c")],
         {"a": "Uno e poi", "b": "Due", "c": "Tre"}),
        ("Apre alle 9. [Comune](https://a.it) Chiude alle 19. [News](https://b.it)", [("Comune", "a"), ("News", "b")],
         dict.fromkeys("ab", "Apre alle 9. Comune Chiude alle 19. News")),
        ("Secondo [Comune](https://a.it) apre alle 9.", [("Comune", "a")], {"a": "Secondo Comune apre alle 9."}),
        ("Apre alle 9.\n([a](https://a.it))\nForse piove.", [("a", "a")], {"a": "Apre alle 9."}),
        ("[Comune](https://a.it) dice che apre alle 9 ([b](https://b.it)).", [("Comune", "a"), ("b", "b")],
         dict.fromkeys("ab", "Comune dice che apre alle 9.")),
        ("Secondo [Comune](https://a.it), apre alle 9.", [("Comune", "a")], {"a": "Secondo Comune, apre alle 9."}),
        ("Secondo [Comune](https://a.it) apre alle 9, mentre [News](https://b.it) dice alle 10.", [("Comune", "a"), ("News", "b")],
         dict.fromkeys("ab", "Secondo Comune apre alle 9, mentre News dice alle 10.")),
        ("Apre alle 9 (vedi [Comune](https://a.it)), non alle 10.", [("Comune", "a")],
         {"a": "Apre alle 9 (vedi Comune), non alle 10."}),
        ("Secondo [Comune](https://a.it), apre alle 9.\n([b](https://b.it))", [("Comune", "a"), ("b", "b")],
         dict.fromkeys("ab", "Secondo Comune, apre alle 9.")),
    ],
)  # fmt: skip
def test_each_address_has_the_text_beside_it(monkeypatch, text, names, expected):
    assert read(monkeypatch, text, *marked(*names)) == expected


@pytest.mark.parametrize(
    "text,names,expected",
    [
        ("Fonte [a](https://a.it) e [b](https://b.it): apre alle 9", "ab", "Fonte a e b: apre alle 9"),
        ("- [a](https://a.it), [b](https://b.it) e [c](https://c.it): apre alle 9", "abc", "a, b e c: apre alle 9"),
        ("Secondo [a](https://a.it) e [b](https://b.it) apre alle 9.", "ab", "Secondo a e b apre alle 9."),
        ("Fonte ([a](https://a.it)) e ([b](https://b.it)): apre alle 9", "ab", "Fonte: apre alle 9"),
        ("Apre alle 9 [a](https://a.it) e [b](https://b.it)", "ab", "Apre alle 9 a e b"),
        ("Apre alle 9 ([a](https://a.it), [b](https://b.it)).\nForse piove.", "ab", "Apre alle 9."),
    ],
)  # fmt: skip
def test_sources_named_together_have_the_same_text(monkeypatch, text, names, expected):
    assert read(monkeypatch, text, *marked(*zip(names, names))) == dict.fromkeys(names, expected)


@pytest.mark.parametrize(
    "text,expected",
    [("Fonte [1] e [2]: apre alle 9", "Fonte: apre alle 9"), ("[1] e [2]: apre alle 9", "apre alle 9"),
     ("[1][2] Apre alle 9", "Apre alle 9"), ("Apre alle 9.\n[1] e [2]", "Apre alle 9.")],
)  # fmt: skip
def test_reference_marks_named_together(monkeypatch, text, expected):
    assert read(monkeypatch, text, ("[1]", "a", "https://a.it"), ("[2]", "b", "https://b.it")) == {"a": expected, "b": expected}


def test_sources_named_together_and_another_after_the_text(monkeypatch):
    text = "Fonte [a](https://a.it) e [b](https://b.it): apre alle 9 ([c](https://c.it))."
    assert read(monkeypatch, text, *marked(*zip("abc", "abc"))) == dict.fromkeys("abc", "Fonte a e b: apre alle 9.")


@pytest.mark.parametrize(
    "text,expected",
    [("Fonte [1]: apre alle 9", "Fonte: apre alle 9"), ("Secondo [1] apre alle 9 (d'estate).", "Secondo apre alle 9 (d'estate)."),
     ("(Forse) apre alle 9 【1】, dice print()", "(Forse) apre alle 9, dice print()")],
)  # fmt: skip
def test_a_reference_mark_inside_a_line(monkeypatch, text, expected):
    mark = "【1】" if "【" in text else "[1]"
    assert read(monkeypatch, text, (mark, "a", "https://a.it")) == {"a": expected}


@pytest.mark.parametrize("text", ["[1] e " * 3000, "[1]\n" * 3000, "[1]" + " " * 30_000 + "x", "(" * 30_000 + "[1]"])
def test_a_long_answer_is_read_at_once(monkeypatch, text):
    begun = time.process_time()
    searched(monkeypatch, cited(text, *[("[1]", "a", "https://a.it")] * text.count("[1]")))
    assert time.process_time() - begun < 2


def test_a_line_with_no_words_says_nothing(monkeypatch):
    assert read(monkeypatch, "** [1] **\nApre alle 9.", ("[1]", "a", "https://a.it")) == {}


def test_an_address_with_parentheses(monkeypatch):
    url = "https://it.wikipedia.org/wiki/Rust_(l)"
    result, _ = searched(monkeypatch, cited(f"[Rust]({url})", (f"[Rust]({url})", "Rust", url)))
    assert result.passages == (Passage("Rust", url, "Rust"),)


@pytest.mark.parametrize("url", ["?utm_source=openai#x", "?utm_source=openai&y=1", "?y=1&utm_source=openai", "?utm_source=openai"])
def test_the_tag_of_the_service_is_taken_away(monkeypatch, url):
    result, _ = searched(monkeypatch, cited("Uno. [1]", ("[1]", "T", f"https://a.it/{url}")))
    assert result.passages[0].url == {"#x": "https://a.it/#x", "=1": "https://a.it/?y=1"}.get(url[-2:], "https://a.it/" + ("?y=1" if "y=1" in url else ""))


def test_a_paid_answer_of_an_unknown_form_is_charged(monkeypatch):
    broken = cited("Uno. [1] Due. [2]", ("[1]", "T", A.url), ("[2]", "T", B.url))
    broken.output[-1].content[0].annotations[0].start_index = None
    result, _ = searched(monkeypatch, broken)
    assert result.usage == Usage(30, 7) and result.problem is None  # the other citation can be read
    broken.output[-1].content[0].annotations = 3
    result, _ = searched(monkeypatch, broken)
    assert result.problem and result.usage == Usage(30, 7) and result.fee == FEE
    broken.output[0] = SimpleNamespace(type="web_search_call")
    assert searched(monkeypatch, broken)[0].fee == FEE  # when in doubt it was paid


@pytest.mark.parametrize("answer", ["<html>", None, SimpleNamespace(), ValueError("secret"), UnicodeEncodeError("ascii", "secret", 0, 1, "x")])
def test_an_answer_that_is_not_one(monkeypatch, answer):
    with pytest.raises(WebSearchError) as error:
        searched(monkeypatch, answer)
    assert "secret" not in str(error.value)


# who obeys the setting


@pytest.fixture
def real_wanted(monkeypatch, fake_provider):
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    return fake_provider


@pytest.mark.parametrize("main", [chat.main, web_command.main])
def test_real_without_a_key_in_the_conversations(real_wanted, monkeypatch, capsys, main):
    monkeypatch.setattr(web_command, "serve", lambda *args: pytest.fail("served"))
    monkeypatch.setattr("sys.stdin", io.StringIO("ciao\n"))
    assert main([]) == 1
    assert "IRIS_WEB_SEARCH" in capsys.readouterr().err and real_wanted.calls == []


def test_the_page_offers_the_one_of_the_configuration(real_wanted, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    given = {}

    class Seen(Exception):
        pass

    def live(*args, **options):
        given.update(options)
        raise Seen

    monkeypatch.setattr(web_command, "LiveConversation", live)
    with pytest.raises(Seen):
        web_command.main([])
    spec, _ = given["web"](Meter(FakeProvider(), "m"))
    assert "simulated" not in spec.description


def test_a_value_not_known_stops_a_command(monkeypatch, fake_provider, capsys):
    monkeypatch.setenv("IRIS_WEB_SEARCH", "google")
    assert agent_hello.main(["ciao"]) == 1
    assert "IRIS_WEB_SEARCH" in capsys.readouterr().err and fake_provider.calls == []


def test_the_suite_and_the_demos_never_search_the_real_web(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("IRIS_WEB_SEARCH", "openai")
    monkeypatch.setattr(OpenAIWebSearch, "__init__", lambda *args: pytest.fail("the real search was made"))
    assert verification.main([]) == 0
    assert demo_strumenti.main(["lettura"]) == 0
    assert '"simulated": true' in capsys.readouterr().out
