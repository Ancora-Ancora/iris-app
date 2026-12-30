import logging
from datetime import datetime

import pytest

from iris.harness.compaction import PENDING_INSTRUCTIONS, SUMMARY_INSTRUCTIONS, render
from iris.harness.context_archive import ContextArchive, split_lines
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import ProviderError
from iris.harness.tokens import message_tokens, tools_tokens
from iris.mock_backend.store import Store
from iris.modes import Mode
from iris.schemas.context import ContextBudgetExceeded, ContextPolicy, Message
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import RiskLevel, ToolResult
from iris.skills import Skill
from iris.tools import build_registry

AT = datetime.fromisoformat("2026-12-18T10:00:00+01:00")
RISKS = {"note": RiskLevel.SIDE_EFFECT, "send": RiskLevel.CRITICAL, "read": RiskLevel.READ_ONLY}
LOGGER = "iris.harness.context_manager"
ESTIMATE = "Left to do (the model's estimate, not verified):"
PAD = " blah" * 60
# Compaction off: above the budget only a Restart helps. About eight padded exchanges fit.
OFF = ContextPolicy(max_tokens=2000, compact_threshold=1, max_tool_result_tokens=500)


def reply(text: str, finish_reason: str = "stop", usage: Usage = Usage(100, 10)) -> LLMResponse:
    return LLMResponse(text, [], usage, finish_reason)


class Model:
    """A function in place of the provider: records each request, repeats its last answer."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers) or [reply("Call the bank.")]
        self.requests: list[list[dict]] = []

    def __call__(self, messages: list[dict]) -> LLMResponse:
        self.requests.append(messages)
        answer = self.answers[min(len(self.requests), len(self.answers)) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    @property
    def kinds(self) -> list[str]:
        names = {SUMMARY_INSTRUCTIONS: "summary", PENDING_INSTRUCTIONS: "estimate"}
        return [names[r[0]["content"]] for r in self.requests]


class RecordingArchive(ContextArchive):
    def __init__(self, failing: bool = False) -> None:
        super().__init__(500)
        self.failing = failing
        self.saved: list[tuple[str, str]] = []

    def save(self, content: str, kind: str) -> str:
        if self.failing:
            raise OSError("disk says " + content)
        self.saved.append((kind, content))
        return super().save(content, kind)


def manager(model=None, policy: ContextPolicy = OFF, archive=None, risk=RISKS.get) -> ContextManager:
    return ContextManager("ID", policy, archive, complete=model, risk=risk)


def finished(*turns: Turn, text: str = "answer", run_id: str = "r") -> AgentRun:
    return AgentRun(run_id, list(turns), text, StopReason.COMPLETED, Usage(0, 0), AT, AT)


def open_run(*turns: Turn) -> AgentRun:
    return AgentRun("open", list(turns), None, None, Usage(0, 0), AT, None)


def turn(*calls: tuple[str, str, str | None], index: int = 1, arguments: str = "{}") -> Turn:
    """A handled Turn: one (tool name, content, error) per call."""
    ids = [f"{index}-{i}" for i in range(len(calls))]
    return Turn(
        index,
        [ToolCall(i, name, arguments) for i, (name, _, _) in zip(ids, calls)],
        [ToolResult(i, content, error) for i, (_, content, error) in zip(ids, calls)],
        None,
    )


def exchange(m: ContextManager, name: str, *turns: Turn, protected: bool = False) -> None:
    m.start(f"question {name}{PAD}", at=AT)
    m.keep(finished(*turns, text=f"answer {name}{PAD}", run_id=name), protected=protected)


def talk(m: ContextManager, count: int = 10, prefix: str = "") -> None:
    for i in range(count):
        exchange(m, f"{prefix}{i}")


def ask(m: ContextManager, *turns: Turn, text: str = "now") -> list[Message]:
    m.start(text, at=AT)
    return m.build(open_run(*turns))


def whole(fill, *turns: Turn) -> list[Message]:
    """The Context with nothing reduced."""
    m = manager(policy=ContextPolicy(100_000, 1, max_tool_result_tokens=500))
    fill(m)
    return ask(m, *turns)


def tokens(messages: list[Message]) -> int:
    return sum(message_tokens(m) for m in messages)


def section(handoff: Message, title: str, end: str) -> list[str]:
    lines = handoff.content.split("\n")
    start = lines.index(title) + 1
    return lines[start : lines.index(end, start)]


def done(handoff: Message) -> list[str]:
    return section(handoff, "Already done (from the record):", "Produced:")


def produced(handoff: Message) -> list[str]:
    lines = handoff.content.split("\n")
    end = ESTIMATE if ESTIMATE in lines else "Left to do: not available."
    return section(handoff, "Produced:", end)


def reference(handoff: Message) -> str:
    return handoff.content.split("archived whole: ")[1].split(";")[0]


def is_handoff(message: Message) -> bool:
    return message.role == "user" and not message.pinned and message.content.startswith("[restart: ")


def warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


# --- the clean Context ---


def test_restart_from_a_clean_context_and_the_previous_one_is_archived():
    archive, model = RecordingArchive(), Model()

    def fill(m):
        exchange(m, "marked", protected=True)
        talk(m)

    m = manager(model, archive=archive)
    fill(m)
    messages = ask(m)
    before = whole(fill)
    assert tokens(before) > 2000 >= tokens(messages)
    assert len(messages) == 4 and is_handoff(messages[1])
    assert [messages[0], messages[2], messages[3]] == [before[0], before[1], before[-1]]
    assert messages[1].content == (
        "[restart: the conversation goes on from a clean context. The previous one is archived "
        "whole: arc-1; read details with read_archive]\nGoal: the request in progress, below.\n"
        "Already done (from the record):\n- nothing\nProduced:\n- nothing\n"
        f"{ESTIMATE}\nCall the bank."
    )
    assert archive.saved == [("compacted", render(before))]

    read: list[str] = []
    total = archive.size("arc-1")[0]
    while len(read) < total:
        portion = archive.read(reference(messages[1]), len(read), 40).split("\n")
        read += [line for line in portion if not line.startswith("[cut: ")]
    assert read == split_lines(render(before))[0]

    assert model.kinds == ["estimate"]
    assert "Goal: now\n" in model.requests[0][1]["content"]
    assert "question 9" in model.requests[0][1]["content"]
    assert sum(message_tokens(Message(**x)) for x in model.requests[0]) <= 2000
    measures = m.measures
    assert (measures.restarts, measures.compactions, measures.summaries) == (1, 0, Usage(100, 10))
    assert measures.requests[0].tokens == tokens(messages)


def test_restart_after_a_compaction_that_is_not_enough():
    model = Model(reply("They talked."), reply("Call the bank."))
    m = manager(model, ContextPolicy(2000, 0.8, keep_recent=6, max_tool_result_tokens=500))
    talk(m, 6)
    # the recent messages alone exceed the budget
    turns = [turn(("read", "x" * 1400, None), index=i, arguments="y" * 1400) for i in range(1, 4)]
    messages = ask(m, *turns)
    assert model.kinds == ["summary", "estimate"]
    assert (m.measures.compactions, m.measures.restarts) == (1, 1)
    assert len(messages) == 3 and is_handoff(messages[1]) and reference(messages[1]) == "arc-2"
    assert "is archived: arc-1;" in m._archive.read("arc-2", 0, 5)


def test_compaction_is_not_enough_with_a_protected_message():
    archive, model = RecordingArchive(), Model(reply("They talked."), reply("Call the bank."))
    policy = ContextPolicy(2000, 0.8, keep_recent=6, max_tool_result_tokens=500)
    # The recent messages alone exceed the budget.
    turns = [turn(("read", "x" * 1400, None), index=i, arguments="y" * 1400) for i in range(1, 4)]

    def fill(m):
        exchange(m, "marked", protected=True)
        talk(m, 6)

    m = manager(model, policy, archive)
    fill(m)
    messages = ask(m, *turns)
    original = whole(fill, *turns)
    assert (m.measures.compactions, m.measures.restarts) == (1, 1)

    identity, handoff, marked, request = messages
    assert identity == original[0] and marked == original[1] and request == original[-7]
    assert is_handoff(handoff) and handoff.content.split("\n")[1] == "Goal: the request in progress, below."
    assert tokens(messages) <= 2000

    # The Context left behind is the compacted one, whole: the rest is in the summary's reference.
    summary = Message(
        "user",
        "[summary of the earlier conversation, written by the model. The original is archived: "
        "arc-1; read details with read_archive]\nThey talked.",
    )
    before = [original[0], summary, original[1], *original[-7:]]
    assert reference(handoff) == "arc-2" and tokens(before) > 2000
    read: list[str] = []
    while len(read) < archive.size("arc-2")[0]:
        portion = archive.read("arc-2", len(read), 40).split("\n")
        read += [line for line in portion if not line.startswith("[cut: ")]
    assert read == split_lines(render(before))[0]


def test_protected_turn_of_the_run_in_progress_appears_once_with_its_outcomes():
    denied = turn(("send", "", "DENIED"), ("note", "saved", None))
    m = manager(Model())
    talk(m)
    messages = ask(m, denied)
    assert [x.role for x in messages] == ["system", "user", "assistant", "tool", "tool", "user"]
    assert messages[2].tool_calls == denied.proposed_calls
    assert [x.tool_call_id for x in messages[3:5]] == ["1-0", "1-1"]
    assert messages[5].content.endswith("\n\nnow")


def test_tools_offered_count_in_the_clean_context():
    def sent(tools, budget):
        m = manager(policy=ContextPolicy(budget, 1))
        m.offer(tools)
        talk(m)
        return ask(m)

    tools = [{"name": "a", "parameters": {}}]
    clean = sent(None, 2000)
    # measured with a reference as long as any will be in practice
    longer = Message("user", clean[1].content.replace("arc-1;", "arc-999999;"))
    size = tokens([clean[0], longer, clean[2]]) + tools_tokens(tools)
    assert is_handoff(sent(tools, size)[1])
    with pytest.raises(ContextBudgetExceeded) as error:
        sent(tools, size - 1)
    assert (error.value.needed, error.value.budget) == (size, size - 1)


def test_extra_items_are_placed_before_the_request():
    m = manager(Model())
    talk(m)
    m.start("now", at=AT)
    messages = m.build(open_run(), [Message("user", "extra")])
    assert is_handoff(messages[1]) and messages[2].content == "extra"
    assert messages[3].content.endswith("now") and len(messages) == 4


def test_reused_prefix_stops_at_the_head():
    m = manager(Model())
    talk(m, 5)
    first = ask(m)
    m.keep(finished())
    talk(m, 5, "later ")
    ask(m)
    assert m.measures.restarts == 1
    assert m.measures.requests[1].reused == message_tokens(first[0])


# --- the Handoff ---


def test_handoff_lists_only_real_actions():
    model = Model(reply("The reminder was set.\nAnswer Marta."))
    m = manager(model)
    exchange(m, "a", turn(("note", "saved", None)))
    exchange(m, "b", turn(("send", "", "DENIED")))
    exchange(m, "c", turn(("read", "", "boom")))
    talk(m)
    handoff = ask(m)[1]
    assert done(handoff) == ["- note({}): done", "- send({}): denied", "- read({}): failed"]
    facts, estimate = handoff.content.split(f"\n{ESTIMATE}\n")
    assert "reminder" not in facts and estimate == "The reminder was set.\nAnswer Marta."


def test_what_was_produced():
    m = manager(Model())
    exchange(m, "a", turn(("read", "r" * 1600, None), ("note", "saved\nas 7", None), ("read", "small", None)))
    exchange(m, "b", turn(("send", "s" * 300, None), ("note", "", "boom")))
    talk(m)
    lines = produced(ask(m)[1])
    assert lines[:2] == ["- arc-1: result of read", "- note: saved as 7"]
    assert lines[2].startswith("- send: sss") and lines[2].endswith("s…") and len(lines[2]) == 200
    assert len(lines) == 3


def test_without_risk_every_successful_call_is_listed_as_produced():
    m = manager(risk=None)
    exchange(m, "a", turn(("read", "small", None)))
    talk(m)
    assert produced(ask(m)[1]) == ["- read: small"]


def test_actions_of_earlier_requests_survive_two_restarts():
    archive = RecordingArchive()
    m = manager(Model(), archive=archive)
    exchange(m, "first", turn(("note", "saved", None), arguments='{"content": "milk"}'))
    talk(m)
    first = ask(m, turn(("read", "x", None)))[1]
    expected = ['- note({"content": "milk"}): done', "- read({}): done"]
    assert done(first) == expected
    m.keep(finished(turn(("read", "x", None)), run_id="open"))
    talk(m, prefix="later ")
    second = ask(m)[1]
    assert done(second) == expected
    assert (m.measures.restarts, reference(second)) == (2, "arc-2")
    assert first.content in archive.saved[1][1] and "question 0" not in archive.saved[1][1]


def test_handoff_absorbed_by_a_summary_passes_on_its_reference():
    policy = ContextPolicy(2000, 0.8, max_tool_result_tokens=500)
    # the compaction fails, so the Conversation restarts; later one succeeds
    model = Model(reply("cut", "length"), reply("They talked."))
    m = manager(model, policy)
    talk(m)
    assert is_handoff(ask(m)[1])
    m.keep(finished())
    talk(m, 8, "later ")
    summary = ask(m)[1].content
    assert "The original is archived: arc-2, arc-3;" in summary


# --- no estimate ---


@pytest.mark.parametrize("failure", [ProviderError("down blah"), reply(" "), reply("cut", "length")])
def test_restart_without_the_estimate(failure, caplog):
    model = Model(failure)
    m = manager(model, ContextPolicy(2000, 0.8))
    talk(m)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        handoff = ask(m)[1]
    assert is_handoff(handoff) and handoff.content.endswith("\nLeft to do: not available.")
    assert model.kinds == ["summary"]
    assert len(warnings(caplog)) == 2 and "blah" not in caplog.text

    for other in (Model(failure), None):  # compaction off, then no model at all
        m = manager(other)
        talk(m)
        assert ask(m)[1].content == handoff.content.replace("arc-2", "arc-1")
        assert m.measures.restarts == 1


def test_compaction_request_too_large_does_not_prevent_the_estimate():
    model = Model()
    m = manager(model, ContextPolicy(2000, 0.8, keep_recent=0))
    talk(m, 12)
    assert ask(m)[1].content.endswith(f"{ESTIMATE}\nCall the bank.")
    assert model.kinds == ["estimate"]


def test_estimate_that_does_not_fit_is_left_out(caplog):
    model = Model(reply("z" * 9000))
    m = manager(model)
    talk(m)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert ask(m)[1].content.endswith("\nLeft to do: not available.")
    lines = warnings(caplog)
    assert len(lines) == 2 and lines[0].startswith("the conversation was not summarised: ")
    assert "zzz" not in caplog.text
    assert m.measures.summaries == Usage(100, 10)


def test_no_estimate_when_the_newest_message_does_not_fit_its_request(caplog):
    model = Model()
    m = manager(model)
    talk(m, 2)
    newest = turn(("read", "", "boom " * 1200))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        messages = ask(m, newest)
    assert messages[1].content.endswith("\nLeft to do: not available.")
    assert model.requests == []
    lines = warnings(caplog)
    assert len(lines) == 2 and lines[0].startswith("the conversation was not summarised: ")
    assert "boom" not in caplog.text and m._progress.unsummarised is None


# --- no Restart ---


def test_protected_messages_above_the_budget():
    archive, model = RecordingArchive(), Model()
    m = manager(model, archive=archive)
    for i in range(10):
        exchange(m, str(i), protected=True)
    m.start("y" * 3600, at=AT)
    with pytest.raises(ContextBudgetExceeded):
        m.build(open_run())
    assert model.requests == [] and archive.saved == []
    assert m.measures.restarts == 0 and m.measures.requests == ()


def test_nothing_to_leave_behind():
    archive = RecordingArchive()
    m = manager(Model(), archive=archive)
    with pytest.raises(ContextBudgetExceeded) as error:
        ask(m, text="y" * 9000)
    assert error.value.needed == tokens(whole(lambda m: None)) + 2999
    assert archive.saved == []


def test_a_handoff_alone_is_not_left_behind_again():
    archive, model = RecordingArchive(), Model()
    m = manager(model, archive=archive)
    talk(m)
    ask(m)
    with pytest.raises(ContextBudgetExceeded):
        m.offer([{"name": "a" * 6000}])
        m.build(open_run())
    with pytest.raises(ContextBudgetExceeded):
        m.offer(None)
        m.restart("now", open_run())
    assert len(archive.saved) == len(model.requests) == m.measures.restarts == 1


def test_a_handoff_is_replaced_when_a_smaller_one_makes_room_for_a_protected_turn():
    archive, model = RecordingArchive(), Model(reply("word " * 100), reply("Call the bank."))
    m = manager(model, archive=archive)
    talk(m)
    first = ask(m)
    critical = turn(("send", "s" * 5100, None))
    messages = m.build(open_run(critical))
    assert m.measures.restarts == 2 and tokens(messages) <= 2000
    assert is_handoff(messages[1]) and reference(messages[1]) == "arc-2"
    assert done(messages[1]) == ["- send({}): done"]
    assert [x.role for x in messages[2:]] == ["assistant", "tool", "user"]
    assert messages[3].content == "s" * 5100
    assert first[1].content in archive.saved[1][1]


def test_nothing_is_archived_for_a_clean_context_then_refused():
    def sent(budget):
        archive = RecordingArchive()
        for _ in range(9):
            archive.save("x", "compacted")
        m = manager(policy=ContextPolicy(budget, 1), archive=archive)
        talk(m)
        try:
            return ask(m), archive
        except ContextBudgetExceeded:
            return None, archive

    size = tokens(sent(2000)[0])
    for budget in range(size - 5, size + 5):
        messages, archive = sent(budget)
        assert len(archive.saved) == (9 if messages is None else 10)


@pytest.mark.parametrize("threshold", [0.8, 1])
def test_pending_call_prevents_the_restart(threshold):
    archive, model = RecordingArchive(), Model()
    m = manager(model, ContextPolicy(2000, threshold), archive)
    talk(m)
    m.start("now", at=AT)
    pending = Turn(1, [ToolCall("a", "note", "{}"), ToolCall("b", "note", "{}")], [ToolResult("a", "ok", None)], None)
    with pytest.raises(ContextBudgetExceeded):
        m.build(open_run(pending))
    with pytest.raises(ValueError):
        m.restart("now", open_run(pending))
    assert model.requests == [] and archive.saved == []


def test_pending_turn_is_not_compacted_then_kept():
    model = Model(reply("They talked."))
    m = manager(model, ContextPolicy(100_000, 0.005))
    talk(m)
    m.start("now", at=AT)
    pending = Turn(1, [ToolCall("a", "note", "{}")], [], None)
    m.build(open_run(pending))
    assert model.requests == []
    m.keep(finished(pending, text="final words"))
    messages = ask(m)
    assert m.measures.compactions == 1
    assert messages[-2].content == "final words"
    assert all(not x.tool_calls for x in messages)


def test_failing_archive(caplog):
    model = Model()
    m = manager(model, archive=RecordingArchive(failing=True))
    talk(m)
    m.start("now", at=AT)
    for _ in range(2):
        with pytest.raises(ContextBudgetExceeded) as error:
            m.build(open_run())
        assert error.value.needed == tokens(whole(talk)) > 2000
    assert model.requests == [] and m.measures.restarts == 0
    assert len(warnings(caplog)) == 2 and "blah" not in caplog.text


# --- going on ---


def test_building_again_and_going_on_after_a_restart():
    archive, model = RecordingArchive(), Model()
    m = manager(model, archive=archive)
    talk(m)
    first = ask(m)
    assert m.build(open_run()) == first
    later = m.build(open_run(turn(("note", "ok", None))))
    assert later[: len(first)] == first
    assert [x.role for x in later[len(first) :]] == ["assistant", "tool"]
    assert len(model.requests) == len(archive.saved) == m.measures.restarts == 1


def test_request_after_a_restart_keeps_its_place_and_is_released_at_keep():
    m = manager(Model())
    talk(m)
    ask(m, turn(("send", "", "DENIED")))
    later = [turn(("send", "", "DENIED")), turn(("note", "ok", None), index=2)]
    messages = m.build(open_run(*later), [Message("user", "extra")])
    assert [x.content for x in messages[4:5]] == ["extra"] and messages[5].content.endswith("now")
    m.keep(finished(*later, run_id="open"))
    released = ask(m, text="next")
    (request,) = [x for x in released if x.content.endswith("\n\nnow")]
    assert not request.pinned


def test_interrupted_estimate_leaves_no_restart():
    m = manager(Model(KeyboardInterrupt(), reply("Call the bank.")))
    talk(m)
    with pytest.raises(KeyboardInterrupt):
        ask(m)
    assert m.measures.restarts == 0
    assert m.build(open_run())[1].content.endswith("Call the bank.")


def test_start_without_keep_drops_the_restart():
    m = manager(Model())
    talk(m)
    kept = m.measures
    ask(m, text="dropped")
    m.start("now", at=AT)
    assert m.measures == kept
    assert "dropped" not in "".join(x.content for x in m.build(open_run()))


def test_restart_is_logged_as_a_warning(caplog):
    m = manager(Model())
    talk(m)
    ask(m)
    assert warnings(caplog) == [
        "restart: the conversation goes on from a clean context; details may now be only in the archive (arc-1)"
    ]


# --- called directly ---


def test_restart_called_directly_opens_the_request():
    m = manager(Model())
    run = open_run(turn(("note", "saved", None)))
    messages = m.restart("buy milk", run)
    assert [x.role for x in messages] == ["system", "user", "user"]
    assert "\nGoal: the request in progress, below.\n" in messages[1].content
    assert messages[2].content.endswith("\n\nbuy milk") and messages[2].pinned
    assert done(messages[1]) == ["- note({}): done"]
    assert m.build(run) == messages


def test_restart_with_another_goal_names_it():
    m = manager(Model())
    talk(m, 1)
    m.start("now", at=AT)
    messages = m.restart("plan the trip", open_run())
    assert "\nGoal: plan the trip\n" in messages[1].content and messages[2].content.endswith("now")


# --- a change of Mode ---


def test_a_skill_loaded_is_not_told_as_produced_in_a_mode_without_skills():
    archive = RecordingArchive()
    skill = Skill("journal", "Writes a page of diary.", "Ask, then write.", {})

    def mode_registry(*skills: Skill):
        mode = Mode("m", "identity", "identity", frozenset({"save_note"}), skills)
        return mode.equip(build_registry(Store(), archive))

    worn = [mode_registry(skill)]
    m = manager(archive=archive, risk=lambda name: worn[0].risk(name))
    exchange(m, "load", turn(("load_skill", skill.instructions, None), ("save_note", "saved: milk", None)))
    worn[0] = mode_registry()
    assert "load_skill" not in [spec.name for spec in worn[0].specs()]
    m.change_system("NEW")

    messages = m.restart("goal", open_run())
    handoff = next(x for x in messages if is_handoff(x))
    assert messages[0].content == "NEW"
    assert done(handoff)[0].startswith("- load_skill")
    assert produced(handoff) == ["- save_note: saved: milk"]
