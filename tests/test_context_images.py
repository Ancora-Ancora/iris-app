"""Images in the Context: sent again at each request, under its budget, out of it as names."""

import json
from datetime import datetime

import pytest

from iris.exchange import Exchange, read_exchanges, title_of
from iris.files import Files, NotAttachable
from iris.gates.approval import ApprovalGate
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer
from iris.harness.state_manager import StateManager, _messages
from iris.harness.turn_controller import TurnController
from iris.live_conversation import LiveConversation
from iris.mock_backend.store import Store
from iris.schemas.context import ContextPolicy, Message
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.memory import SessionState
from iris.schemas.run import AgentRun, StopReason
from iris.tools import build_registry
from tests.draw_fixtures import MEDIA
from PIL import Image

NOTES = (MEDIA / "appunti.png").read_bytes()
AT = datetime.fromisoformat("2026-12-18T10:00:00+01:00")
HOW = (  # what the request says of an image attached
    "[attached: appunti.png; if asked to save what it holds, one reminder for each thing to do, "
    'and the text of every reminder or note ends with "(appunti.png)"]'
)
COMPACTING = ContextPolicy(max_tokens=100_000, compact_threshold=0, keep_recent=0)


@pytest.fixture
def files(tmp_path):
    files = Files(tmp_path / "files", "anna")
    files.attach("appunti.png", NOTES)
    return files


def talk(files, provider, policy=ContextPolicy(), **options):
    registry = build_registry(Store())
    context = ContextManager("I", policy, **options)
    loop = AgentLoop(provider, registry, ApprovalGate(registry), context, images=files.image)

    def say(content, protected=False):
        run = loop.run(content)
        context.keep(run, protected=protected)
        return run

    return context, say


def images_in(messages):
    return [p for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]


def words_in(messages):
    return "\n".join(
        m["content"] if isinstance(m["content"], str) else "\n".join(p.get("text", "") for p in m["content"])
        for m in messages
    )


def summary(messages):
    return answer("In breve.")


def test_an_image_is_sent_with_each_request_of_the_conversation(files):  # AC1
    provider = ScriptedProvider([answer("Comprare il pane."), answer("Tre.")])
    _, say = talk(files, provider)
    say(files.content("Cosa devo fare?", ["appunti.png"]))
    say("Quante cose?")
    first, second = (messages for messages, _ in provider.requests)
    assert [p["type"] for p in first[-1]["content"]] == ["text", "text", "image"]
    assert first[-1]["content"][0]["text"].startswith("Current date and time")
    assert first[-1]["content"][0]["text"].split("\n\n")[1:] == ["Cosa devo fare?", HOW]
    assert first[-1]["content"][1]["text"] == "[image: appunti.png]"
    assert images_in(first)[0]["data"] == files.image("appunti.png").data
    assert second[: len(first)] == first


def test_a_compaction_leaves_the_name_in_the_archive(files):
    archive = ContextArchive()
    provider = ScriptedProvider([answer("Ok " + "parola " * 100), answer("Bene.")])
    context, say = talk(files, provider, COMPACTING, archive=archive, complete=summary)
    say(files.content("Cosa devo fare?", ["appunti.png"]))
    say("E poi?")
    assert context.measures.compactions == 1
    assert images_in(provider.requests[1][0]) == []
    assert f"Cosa devo fare?\n\n{HOW}\n[image: appunti.png]" in archive.read("arc-1")


def test_a_restart_leaves_the_name_in_the_archive(files):
    archive = ContextArchive(500)
    provider = ScriptedProvider([answer("Ok."), answer("Bene.")])
    policy = ContextPolicy(max_tokens=2600, compact_threshold=1, max_tool_result_tokens=500)
    context, say = talk(files, provider, policy, archive=archive)
    say(files.content("Cosa devo fare?", ["appunti.png"]))
    say("Molte parole " * 300)
    assert context.measures.restarts == 1
    assert images_in(provider.requests[1][0]) == []
    assert "[image: appunti.png]" in archive.read("arc-1")


def test_the_goal_of_a_handoff_is_text(files):
    context, say = talk(files, ScriptedProvider([answer("Ok.")]))
    say("Ciao")
    context.start(files.content("Cosa devo fare?", ["appunti.png"]), at=AT)
    run = AgentRun("r", [], None, None, Usage(0, 0), AT, None)
    messages = context.restart(f"Cosa devo fare?\n\n{HOW}\n[image: appunti.png]", run)
    assert "Goal: the request in progress, below." in messages[1].content
    assert messages[-1].content[-1].kind == "image"


@pytest.mark.parametrize("restart", [False, True])
def test_a_protected_message_keeps_its_image(files, restart):
    policy = ContextPolicy(max_tokens=3000, compact_threshold=1, max_tool_result_tokens=500) if restart else COMPACTING
    provider = ScriptedProvider([answer("Ok."), answer("Bene " + "parola " * 100), answer("Fine.")])
    context, say = talk(files, provider, policy, complete=summary)
    say(files.content("Ricorda questa", ["appunti.png"]), protected=True)
    say("Altro " * 400)
    say("Ancora " * 400)
    assert (context.measures.restarts if restart else context.measures.compactions) >= 1
    assert len(images_in(provider.requests[-1][0])) == 1


def test_images_over_the_budget_stop_the_run_before_any_request(files):
    provider = ScriptedProvider([answer("no")])
    policy = ContextPolicy(max_tokens=1000, max_tool_result_tokens=500)
    _, say = talk(files, provider, policy)
    run = say(files.content("Cosa?", ["appunti.png"]))
    assert run.stop_reason is StopReason.ERROR and "context budget of 1000" in run.stop_detail
    assert provider.requests == []


def test_a_checkpoint_has_the_name_and_sends_the_image_again(files):
    context, say = talk(files, ScriptedProvider([answer("Ok.")]))
    run = say(files.content("Cosa devo fare?", ["appunti.png"]))
    db = Database()
    StateManager(db).save(SessionState("uno", context.conversation(), AT))
    with db.reading() as sql:
        ((text,),) = sql.execute("SELECT messages FROM sessions").fetchall()
    assert "appunti.png" in text and len(text) < 1000
    messages = StateManager(db).load("uno").messages
    assert messages == context.conversation()
    provider = ScriptedProvider([answer("Tre.")])
    again, say = talk(files, provider)
    again.resume(messages, [run])
    say("Quante?")
    assert images_in(provider.requests[0][0])[0]["data"] == files.image("appunti.png").data


def test_an_image_no_longer_there_is_told_and_the_run_goes_on(files, tmp_path):
    provider = ScriptedProvider([answer("Ok."), answer("Non la vedo.")])
    _, say = talk(files, provider)
    say(files.content("Cosa?", ["appunti.png"]))
    (tmp_path / "files/anna/allegati/appunti.png").unlink()
    assert say("E ora?").stop_reason is StopReason.COMPLETED
    last = provider.requests[1][0]
    assert images_in(last) == [] and "[image: appunti.png is no longer there]" in words_in(last)


def test_what_the_version_before_saved_is_read():
    old = [
        {"role": "user", "content": "Ciao", "tool_call_id": None, "pinned": True, "tool_calls": []},
        {"role": "assistant", "content": "", "tool_call_id": None, "pinned": False,
         "tool_calls": [{"id": "c", "name": "recall", "arguments": "{}"}]},
    ]  # fmt: skip
    assert _messages(json.dumps(old)) == [
        Message("user", "Ciao", pinned=True),
        Message("assistant", "", tool_calls=[ToolCall("c", "recall", "{}")]),
    ]
    assert read_exchanges('[{"request": "Ciao"}]') == (Exchange("Ciao"),)
    assert Exchange("Ciao").attachments == ()


def test_the_measures_load_no_image_and_count_what_is_repeated(files):
    asked = []
    provider = ScriptedProvider([answer("Ok."), answer("Bene.")])
    registry = build_registry(Store())
    context = ContextManager("I")

    def images(name):
        asked.append(name)
        return files.image(name)

    loop = AgentLoop(provider, registry, ApprovalGate(registry), context, images=images)
    context.keep(loop.run(files.content("Cosa?", ["appunti.png"])), protected=True)
    context.keep(loop.run("E poi?"))
    assert asked == ["appunti.png"] * 2  # once a request sent
    first, second = context.measures.requests
    assert first.tokens > 900 and second.reused == first.tokens


def live(provider, files, **options):
    return LiveConversation(
        provider, "I", policy=ContextPolicy(), controller=TurnController(), files=files,
        spawn=lambda job: job(), **options,
    )  # fmt: skip


def test_the_page_attaches_by_name(files):
    provider = ScriptedProvider([answer("Ok.")])
    talk_ = live(provider, files)
    talk_.ask(talk_.state().id, "Cosa devo fare?", attachments=["appunti.png"])
    (exchange,) = talk_.state().exchanges
    assert (exchange.request, exchange.attachments) == ("Cosa devo fare?", ("appunti.png",))
    assert exchange.run.final_message == "Ok." and title_of([exchange]) == "Cosa devo fare?"
    assert len(images_in(provider.requests[0][0])) == 1


@pytest.mark.parametrize("names", [["manca.png"], [f"{n}.png" for n in range(5)]])
def test_what_cannot_be_attached_changes_nothing(files, names):
    provider = ScriptedProvider([answer("Ok.")])
    talk_ = live(provider, files)
    before = talk_.state()
    with pytest.raises(NotAttachable):
        talk_.ask(before.id, "Cosa?", attachments=names)
    assert talk_.state() == before and provider.requests == []
    with pytest.raises(NotAttachable):
        without = live(provider, None)
        without.ask(without.state().id, "Cosa?", attachments=["appunti.png"])


def test_another_picture_under_the_name_of_one_deleted_is_not_sent(files, tmp_path):
    from iris.schemas.context import Message, as_provider_dict

    said = Message("user", files.content("Cosa vedi?", ["appunti.png"]))
    assert [p["type"] for p in as_provider_dict(said, files.image)["content"]] == ["text", "text", "image"]
    (kept,) = (tmp_path / "files").rglob("appunti.png")
    kept.unlink()
    Image.new("RGB", (300, 200), "blue").save(tmp_path / "appunti.png")
    assert files.attach_file(str(tmp_path / "appunti.png")) == "appunti.png"
    sent = as_provider_dict(said, files.image)["content"]
    assert sent[-1] == {"type": "text", "text": "[image: appunti.png is no longer there]"}
