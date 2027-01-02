import json
import logging
from dataclasses import replace
from datetime import datetime

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness.compaction import render
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import ProviderError
from iris.harness.tokens import message_tokens, tools_tokens
from iris.harness.tool_turn import handle_calls
from iris.mock_backend.store import Store
from iris.modes import Mode
from iris.planning import todos
from iris.schemas.context import ContextBudgetExceeded, ContextPolicy, Message
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import RiskLevel, ToolResult
from iris.skills import Skill
from iris.tools import build_registry, documents, files
from iris.tools.registry import ToolRegistry
from iris.workspace.workspace import Workspace

AT = datetime.fromisoformat("2026-12-18T10:00:00+01:00")
TOOLS = [{"type": "function", "function": {"name": "a", "parameters": {}}}]
RISKS = {"note": RiskLevel.SIDE_EFFECT, "send": RiskLevel.CRITICAL, "read": RiskLevel.READ_ONLY}
PAD = " blah" * 30
LOGGER = "iris.harness.context_manager"
# The budget is far away and the share is 500 tokens: about five padded exchanges.
POLICY = ContextPolicy(max_tokens=100_000, compact_threshold=0.005)


def reply(text: str, finish_reason: str = "stop", tool_calls=(), usage: Usage = Usage(100, 10)) -> LLMResponse:
    return LLMResponse(text, list(tool_calls), usage, finish_reason)


class Model:
    """A function in place of the provider: records each request, repeats its last answer."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers) or [reply("They talked.")]
        self.requests: list[list[dict]] = []

    def __call__(self, messages: list[dict]) -> LLMResponse:
        self.requests.append(messages)
        answer = self.answers[min(len(self.requests), len(self.answers)) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return answer


class RecordingArchive(ContextArchive):
    def __init__(self) -> None:
        super().__init__()
        self.saved: list[tuple[str, str]] = []

    def save(self, content: str, kind: str) -> str:
        self.saved.append((kind, content))
        return super().save(content, kind)


class FailingArchive(ContextArchive):
    def save(self, content, kind):
        raise OSError("disk says " + content)


def manager(model=None, policy: ContextPolicy = POLICY, archive=None, risk=RISKS.get) -> ContextManager:
    return ContextManager("ID", policy, archive, complete=model, risk=risk)


def finished(turns: list[Turn], text: str = "answer") -> AgentRun:
    return AgentRun("r", turns, text, StopReason.COMPLETED, Usage(0, 0), AT, AT)


def open_run(*turns: Turn) -> AgentRun:
    return AgentRun("open", list(turns), None, None, Usage(0, 0), AT, None)


def turn(*calls: tuple[str, str, str | None], index: int = 1) -> Turn:
    """A handled Turn: one (tool name, content, error) per call."""
    ids = [f"{index}-{i}" for i in range(len(calls))]
    return Turn(
        index,
        [ToolCall(i, name, "{}") for i, (name, _, _) in zip(ids, calls)],
        [ToolResult(i, content, error) for i, (_, content, error) in zip(ids, calls)],
        None,
    )


def exchange(m: ContextManager, name: str, *turns: Turn, protected: bool = False) -> None:
    m.start(f"question {name}{PAD}", at=AT)
    m.keep(finished(list(turns), f"answer {name}{PAD}"), protected=protected)


def talk(m: ContextManager, first: int, count: int) -> None:
    for i in range(first, first + count):
        exchange(m, str(i))


def ask(m: ContextManager, text: str = "now") -> list[Message]:
    m.start(text, at=AT)
    return m.build(open_run())


def uncompacted(fill, text: str = "now") -> list[Message]:
    m = manager()  # no model: nothing is ever compacted
    fill(m)
    return ask(m, text)


def warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def tokens(messages: list[Message]) -> int:
    return sum(message_tokens(m) for m in messages)


# --- what stays and where the summary goes ---


def test_marked_request_survives_two_compactions():
    m = manager(Model())
    exchange(m, "marked", protected=True)
    talk(m, 0, 8)
    first = ask(m)
    marked = Message("user", first[2].content, pinned=True)
    assert first[2] == marked and "question marked" in marked.content
    m.keep(finished([]))
    talk(m, 8, 8)
    second = ask(m)
    assert m.measures.compactions == 2
    assert second[2] == marked
    assert [x.content.startswith("[summary of") for x in second].count(True) == 1


def test_recent_messages_are_identical():
    before = uncompacted(lambda m: talk(m, 0, 8))
    m = manager(Model())
    talk(m, 0, 8)
    after = ask(m)
    assert len(after) == 8 < len(before)  # identity, summary, six recent messages
    assert after[-6:] == before[-6:]


def test_group_across_the_cut_stays_whole():
    m = manager(Model())
    three = turn(("note", "saved 1", None), ("note", "saved 2", None), ("note", "saved 3", None))

    def fill(m):
        talk(m, 0, 8)
        exchange(m, "calls", three)
        exchange(m, "last")

    fill(m)
    after, before = ask(m), uncompacted(fill)
    # recent counts back: request, answer, question, answer, two outcomes; the group starts two before
    assert after[2:] == before[-8:]
    assert after[2].tool_calls == three.proposed_calls
    assert [x.content for x in after[3:6]] == ["saved 1", "saved 2", "saved 3"]


def test_protected_turns_stay_word_for_word():
    denied = turn(("send", "", "DENIED"), ("note", "saved", None))
    performed = turn(("send", "sent to Marta", None))

    def fill(m):
        exchange(m, "denied", denied)
        exchange(m, "performed", performed)
        talk(m, 0, 8)

    m = manager(Model())
    fill(m)
    after, before = ask(m), uncompacted(fill)
    assert after[2:7] == [x for x in before if x.pinned and x.role != "system"][:5]
    assert after[2].tool_calls == denied.proposed_calls
    assert after[5].tool_calls == performed.proposed_calls and after[6].content == "sent to Marta"


def approved(name: str, content: str, error: str | None = None, index: int = 1) -> Turn:
    """A Turn with one call a person said yes to."""
    handled = turn((name, content, error), index=index)
    return replace(handled, results=[replace(handled.results[0], approved=True)])


@pytest.mark.parametrize(("handled", "protected"), [
    (approved("note", "replaced"), True),
    (approved("send", "sent"), True),
    (approved("note", "", "no longer as shown"), False),
    (turn(("note", "", "DENIED")), True),
    (turn(("note", "created", None)), False),
    (turn(("send", "sent", None)), True),
])  # fmt: skip
def test_a_turn_is_protected_by_what_the_person_said_yes_to(handled, protected):
    m = manager(Model())
    exchange(m, "it", handled)
    talk(m, 0, 8)
    messages = ask(m)
    assert m.measures.compactions == 1
    assert any(x.tool_calls == handled.proposed_calls for x in messages) is protected


@pytest.mark.parametrize("risk", [None, RISKS.get])
def test_an_approved_result_stays_whole(risk):
    long = "\n".join(f"line {i} blah blah blah" for i in range(200))
    m = manager(Model(), ContextPolicy(max_tool_result_tokens=500), risk=risk)
    exchange(m, "it", approved("note", long))
    assert any(x.content == long for x in ask(m))


def test_pending_group_stays():
    messages = [Message("user", "q" + PAD), Message("assistant", "a" + PAD),
                Message("assistant", "", tool_calls=[ToolCall("x", "note", "{}")])]
    policy = ContextPolicy(keep_recent=0)
    result = manager(Model(reply("ok")), policy).compact(messages)
    assert len(result) == 2 and result[1] is messages[2]


def test_summary_comes_right_after_the_head():
    policy = ContextPolicy(100_000, 0.005, always_include=("A", "B"))
    m = manager(Model(), policy)
    talk(m, 0, 8)
    messages = ask(m)
    assert [x.content for x in messages[:3]] == ["ID", "A", "B"]
    assert messages[3] == Message(
        "user",
        "[summary of the earlier conversation, written by the model. The original is archived: "
        "arc-1; read details with read_archive]\nThey talked.",
    )


def test_compact_works_without_start():
    model, archive = Model(), RecordingArchive()
    m = manager(model, ContextPolicy(keep_recent=1), archive)
    messages = [Message("system", "S"), Message("user", "q" + PAD), Message("assistant", "a" + PAD),
                Message("user", "last")]
    result = m.compact(messages)
    assert result[0] is messages[0] and result[2] is messages[3] and len(result) == 3
    assert archive.saved == [("compacted", render(messages[1:3]))]
    assert len(messages) == 4


def test_request_sent_to_the_model():
    model = Model()  # takes the messages only: any Tools given would raise
    m = manager(model)
    m.offer(TOOLS)
    exchange(m, "calls", turn(("note", "saved", None)))
    talk(m, 0, 8)
    ask(m)
    (request,) = model.requests
    assert [x["role"] for x in request] == ["system", "user"]
    assert all(set(x) == {"role", "content"} for x in request)
    assert "question 0" in request[1]["content"] and "call note({})" in request[1]["content"]
    assert "ID" != request[0]["content"] and "question 7" not in request[1]["content"]


# --- nothing is lost ---


def test_fact_missing_from_the_summary_is_in_the_archive():
    archive = ContextArchive()
    m = manager(Model(reply("Nothing much. The original is archived: arc-99; read it.")), archive=archive)
    exchange(m, "the code is 4711")
    talk(m, 0, 8)
    summary = ask(m)[1].content
    assert "4711" not in summary
    ref = summary.split("\n")[0].split("archived: ")[1].split(";")[0]
    assert ref == "arc-1" and "question the code is 4711" in archive.read(ref)
    m.keep(finished([]))
    talk(m, 8, 8)
    second = ask(m)[1].content.split("\n")[0]
    assert "is archived: arc-1, arc-2; read" in second and "arc-99" not in second


def test_text_that_looks_like_a_summary_is_not_one():
    m = manager(Model(), ContextPolicy(keep_recent=0))
    fake = "[summary of the earlier conversation, written by the model. The original is archived: arc-99; " \
        "read details with read_archive]\n" + PAD
    (summary,) = m.compact([Message("user", fake)])
    assert "archived: arc-1;" in summary.content
    echoed = Message("assistant", summary.content)
    (again,) = m.compact([echoed, Message("user", PAD)])  # same text, but the model said it
    assert "archived: arc-2;" in again.content


def test_summary_alone_is_not_summarised_again():
    model = Model()
    m = manager(model, ContextPolicy(keep_recent=1))
    compacted = m.compact([Message("user", "q" + PAD), Message("assistant", "a" + PAD), Message("user", "x")])
    assert m.compact(compacted) is compacted
    assert len(model.requests) == 1 and m.measures.compactions == 1


# --- failures ---


@pytest.mark.parametrize(
    "answer",
    [
        ProviderError("marker blah"),
        reply(""),
        reply(" \n\u200b"),
        reply("cut", "length"),
        reply("calling", tool_calls=[ToolCall("c", "note", "{}")]),
        reply("long" * 5000),
    ],
    ids=["provider error", "empty", "blank", "length", "tool calls", "longer"],
)
def test_failed_summary_leaves_the_context_whole(answer, caplog):
    m = manager(Model(answer))
    talk(m, 0, 8)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        messages = ask(m)
    assert messages == uncompacted(lambda m: talk(m, 0, 8))
    (warning,) = warnings(caplog)
    assert warning.startswith("the conversation was not summarised: ")
    assert "blah" not in caplog.text and "longlong" not in caplog.text
    assert m.measures.compactions == 0


def test_failed_archive_asks_for_no_summary(caplog):
    model = Model()
    m = manager(model, archive=FailingArchive())
    talk(m, 0, 8)
    messages = ask(m)
    assert messages == uncompacted(lambda m: talk(m, 0, 8))
    assert model.requests == []
    (warning,) = warnings(caplog)
    assert warning.startswith("the conversation was not summarised: ") and "blah" not in caplog.text


def test_summary_request_above_the_budget_is_not_sent(caplog):
    whole = uncompacted(lambda m: talk(m, 0, 8))
    model, archive = Model(), RecordingArchive()
    # The context fits exactly, but with nothing recent the instructions make the request larger.
    policy = ContextPolicy(tokens(whole), 0.5, keep_recent=0)
    m = manager(model, policy, archive)
    talk(m, 0, 8)
    assert ask(m) == whole
    assert model.requests == [] and archive.saved == []
    assert len(warnings(caplog)) == 1


@pytest.mark.parametrize("smaller", [True, False])
def test_summary_must_be_smaller_than_what_it_replaces(smaller):
    sample = manager(Model(reply("y" * 30)), ContextPolicy(keep_recent=0)).compact([Message("user", PAD * 9)])
    size = message_tokens(sample[0])
    original = [Message("user", "z" * 3 * (size - 4 + smaller))]
    assert message_tokens(original[0]) == size + smaller
    result = manager(Model(reply("y" * 30)), ContextPolicy(keep_recent=0)).compact(original)
    assert (result == sample) is smaller and (result == original) is not smaller


def test_interruption_propagates_and_the_next_build_works():
    m = manager(Model(KeyboardInterrupt(), reply("They talked.")))
    talk(m, 0, 8)
    with pytest.raises(KeyboardInterrupt):
        ask(m)
    assert m.build(open_run())[1].content.endswith("They talked.")
    assert m.measures.compactions == 1


# --- building again ---


@pytest.mark.parametrize("answer", [reply("They talked."), reply("cut", "length")])
def test_building_again_costs_nothing(answer):
    model, archive = Model(answer), RecordingArchive()
    m = manager(model, ContextPolicy(100_000, 0), archive)  # share 0: always above it
    talk(m, 0, 8)
    first = ask(m)
    assert m.build(open_run()) == first
    assert len(model.requests) == 1 and len(archive.saved) == 1
    assert m.measures.requests[1].reused == m.measures.requests[0].tokens


def test_one_more_turn_gives_one_more_attempt():
    model = Model(reply("cut", "length"))
    m = manager(model)
    talk(m, 0, 8)
    ask(m)
    for _ in range(2):
        m.build(open_run(turn(("note", "ok", None))))
    assert len(model.requests) == 2


def test_later_turns_are_added_after_the_checkpoint():
    model = Model()
    m = manager(model)
    talk(m, 0, 8)
    first = ask(m)
    second = m.build(open_run(turn(("note", "ok", None))))
    assert second[: len(first)] == first
    assert [x.role for x in second[len(first):]] == ["assistant", "tool"]
    assert len(model.requests) == 1


def test_request_in_the_checkpoint_keeps_its_place_for_extra_items():
    m = manager(Model(), ContextPolicy(100_000, 0.005, keep_recent=2))
    m.start("open", at=AT)
    turns = [turn(("note", f"saved {i}" + PAD * 3, None), index=i) for i in range(1, 6)]
    extra = [Message("user", "extra")]
    compacted = m.build(open_run(*turns), extra)
    later = m.build(open_run(*turns, turn(("note", "new", None), index=6)), extra)
    assert m.measures.compactions == 1
    for messages in (compacted, later):
        assert messages[1].content.startswith("[summary of")
        assert messages[2].content == "extra" and messages[3].content.endswith("open")
    # a second compaction, with the request already in the checkpoint
    more = [turn(("note", f"saved {i}" + PAD * 3, None), index=i) for i in range(6, 12)]
    again = m.build(open_run(*turns, *more), extra)
    assert m.measures.compactions == 2
    assert again[2].content == "extra" and again[3].content.endswith("open")


@pytest.mark.parametrize("protected", [True, False])
def test_request_in_the_checkpoint_is_released_when_its_run_ends(protected):
    m = manager(Model(), ContextPolicy(100_000, 0.005, keep_recent=2))
    m.start("open", at=AT)
    turns = [turn(("note", f"saved {i}" + PAD * 3, None), index=i) for i in range(1, 6)]
    assert m.build(open_run(*turns))[2].pinned
    m.keep(finished(turns), protected=protected)
    talk(m, 0, 8)
    messages = ask(m)
    assert m.measures.compactions == 2
    assert any(x.content.endswith("\n\nopen") for x in messages) is protected


def test_start_without_keep_drops_the_compaction_too():
    model = Model()
    m = manager(model)
    talk(m, 0, 8)
    kept = m.measures
    first = ask(m, "dropped")
    m.start("now", at=AT)
    assert m.measures == kept
    messages = m.build(open_run())
    assert len(model.requests) == 2 and m.measures.compactions == 1
    assert messages[-1].content.endswith("now") and len(messages) == len(first)
    assert all("dropped" not in x.content for x in messages)


def test_a_failure_in_a_dropped_run_does_not_stop_the_next():
    model = Model(reply("cut", "length"), reply("They talked."))
    m = manager(model)
    talk(m, 0, 8)
    ask(m, "dropped")
    assert ask(m)[1].content.endswith("They talked.")


# --- the share ---


def test_share_one_sends_a_full_budget_whole():
    whole = uncompacted(lambda m: talk(m, 0, 8))
    model = Model()
    m = manager(model, ContextPolicy(tokens(whole), 1))
    talk(m, 0, 8)
    assert ask(m) == whole
    assert model.requests == []


@pytest.mark.parametrize("share", [0.29, 0.57, 0.8])  # 0.29 * 100 and 0.57 * 100 fall below in floats
def test_share_is_strict_and_counts_the_tools(share):
    limit = round(share * 100)
    m = manager(Model(), ContextPolicy(100, share))
    at_share = [Message("user", "x" * 3 * (limit - 4))]
    above = [Message("user", "x" * 3 * (limit - 3))]
    assert (tokens(at_share), tokens(above)) == (limit, limit + 1)
    assert not m.should_compact(at_share) and m.should_compact(above)
    m.offer(TOOLS)
    assert m.should_compact(at_share)
    assert not m.should_compact([Message("user", "x" * 3 * (limit - 4 - tools_tokens(TOOLS)))])


def test_extra_items_take_no_part_in_the_share():
    model = Model()
    m = manager(model)
    talk(m, 0, 1)
    m.start("now", at=AT)
    m.build(open_run(), [Message("user", "e" * 6000)])
    assert m.measures.requests[0].tokens > 500 and model.requests == []


def test_still_above_the_budget_after_a_compaction():
    m = manager(Model(), ContextPolicy(600, 0.5, keep_recent=2))
    talk(m, 0, 2)
    m.start("y" * 3000, at=AT)
    with pytest.raises(ContextBudgetExceeded):
        m.build(open_run())
    assert m.measures.requests == ()


# --- measures ---


def test_measures_of_the_summaries():
    m = manager(Model(reply("cut", "length", usage=Usage(70, 7)), reply("They talked.", usage=Usage(80, 8))))
    m.offer(TOOLS)
    talk(m, 0, 8)
    ask(m)
    assert (m.measures.compactions, m.measures.summaries) == (0, Usage(70, 7))
    messages = m.build(open_run(turn(("note", "ok", None))))
    assert (m.measures.compactions, m.measures.summaries) == (1, Usage(150, 15))
    assert m.measures.requests[1].reused == tools_tokens(TOOLS) + message_tokens(messages[0])
    m.keep(finished([]))
    m.start("next", at=AT)
    assert (m.measures.compactions, m.measures.summaries) == (1, Usage(150, 15))


def test_compaction_is_logged_as_info(caplog):
    m = manager(Model())
    talk(m, 0, 8)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        messages = ask(m)
    assert warnings(caplog) == []
    assert caplog.records[0].getMessage() == (
        f"compaction: 11 messages archived as arc-1, summary of about {message_tokens(messages[1])} tokens"
    )


# --- a change of Mode, and Skills ---

JOURNAL = Skill("journal", "Writes a page of diary.", "Ask three questions, then write the page." + PAD, {})


def mode_registry(archive: ContextArchive, *tools: str, skills: tuple[Skill, ...] = ()):
    mode = Mode("m", "identity", "identity", frozenset(tools), skills)
    return mode.equip(build_registry(Store(), archive))


def test_a_message_sent_stays_word_for_word_in_a_mode_that_cannot_send():
    archive = ContextArchive()
    worn = [mode_registry(archive, "send_message")]
    m = manager(Model(), archive=archive, risk=lambda name: worn[0].risk(name))
    sent = turn(("send_message", "sent to Marta: I am on my way", None))
    exchange(m, "send", sent)
    worn[0] = mode_registry(archive, "save_note")
    assert "send_message" not in [spec.name for spec in worn[0].specs()]
    m.change_system("NEW")
    talk(m, 0, 8)
    messages = ask(m)
    assert m.measures.compactions == 1 and messages[0].content == "NEW"
    call = next(x for x in messages if x.tool_calls)
    assert call.tool_calls == sent.proposed_calls
    assert messages[messages.index(call) + 1].content == "sent to Marta: I am on my way"


def test_a_skill_loaded_again_after_a_compaction_is_whole():
    archive = ContextArchive()
    registry = mode_registry(archive, skills=(JOURNAL,))
    load = ToolCall("1-0", "load_skill", '{"name": "journal"}')
    first = registry.execute(load)
    assert first.content == JOURNAL.instructions
    m = manager(Model(), archive=archive, risk=registry.risk)
    exchange(m, "load", turn(("load_skill", first.content, None)))
    talk(m, 0, 8)
    m.start("again", at=AT)
    compacted = m.build(open_run())
    assert m.measures.compactions == 1
    assert not any(JOURNAL.instructions in x.content for x in compacted)
    again = registry.execute(load)
    messages = m.build(open_run(Turn(1, [load], [again], None)))
    assert messages[-1].content == JOURNAL.instructions


def test_a_file_replaced_or_deleted_stays_word_for_word_and_one_created_does_not(tmp_path):
    workspace = Workspace.for_user("a", root=tmp_path / "files")
    registry = ToolRegistry()
    for spec, fn in files.make(workspace):
        registry.register(spec, fn)
    registry.register(documents.SPEC, documents.make(workspace))
    for name in ("a.md", "b.md", "c.md"):
        workspace.create(name, b"vecchio")
    workspace.create("r.pdf", b"vecchio")
    document = {"markdown": "Nuovo", "formato": "pdf", "nome": "r"}
    asked = [
        ("write_file", {"path": "a.md", "content": "replaced-by-text"}, True),
        ("crea_documento", document, True),
        ("delete_file", {"path": "b.md"}, True),
        ("write_file", {"path": "c.md", "content": "denied-text"}, False),
        ("write_file", {"path": "new.md", "content": "created-text"}, True),
    ]
    m = manager(Model(), risk=registry.risk)
    for number, (tool, arguments, answer) in enumerate(asked):
        call = ToolCall(f"call-{number}", tool, json.dumps(arguments))
        gate = ApprovalGate(registry, lambda question, answer=answer: answer)
        (outcome,) = handle_calls([call], "tool_calls", registry, gate)
        exchange(m, str(number), Turn(1, [call], [outcome.result], None))
    talk(m, 10, 8)

    sent = ask(m)

    kept = {message.tool_call_id for message in sent if message.role == "tool"}
    assert kept == {"call-0", "call-1", "call-2", "call-3"}
    assert any("replaced-by-text" in str(message.tool_calls) for message in sent)
    assert not any("created-text" in str(message.tool_calls) for message in sent)


def test_the_plan_is_read_again_after_a_compaction(tmp_path):
    workspace = Workspace.for_user("a", root=tmp_path / "files")
    registry = ToolRegistry()
    for spec, fn in files.make(workspace):
        registry.register(spec, fn)
    registry.register(todos.SPEC, todos.make(workspace))

    def performed(index: int, name: str, **arguments) -> Turn:
        calls = [ToolCall(f"plan-{index}", name, json.dumps(arguments))]
        (outcome,) = handle_calls(calls, "tool_calls", registry, ApprovalGate(registry, lambda description: False))
        assert outcome.result.error is None
        return Turn(index, calls, [outcome.result], None)

    def plan(*steps: tuple[str, str]) -> list[dict]:
        return [{"text": text, "status": status} for text, status in steps]

    first = plan(("Gather the bills", "IN_PROGRESS"), ("Sum them", "PENDING"), ("Write the total", "PENDING"))
    last = plan(("Gather the bills", "DONE"), ("Sum them", "IN_PROGRESS"), ("Write the total", "PENDING"))
    m = manager(Model(), risk=registry.risk)
    exchange(m, "first", performed(1, "write_todos", todos=first))
    exchange(m, "last", performed(2, "write_todos", todos=last))
    talk(m, 0, 8)

    context = ask(m)

    # Neither list is in the Context any more: only the file has the Plan.
    assert m.measures.compactions == 1
    assert "Gather the bills" not in str(context) and "write_todos" not in str(context)
    read = performed(3, "read_file", path=todos.PLAN).results[0].content
    assert [line for line in read.split("\n") if line.startswith(("1\t", "2\t", "3\t", "4\t"))][1:] == [
        "2\t- [x] Gather the bills (fatto)",
        "3\t- [ ] Sum them (in corso)",
        "4\t- [ ] Write the total (da fare)",
    ]
