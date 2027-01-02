import logging
import re
import sys
import json
from pathlib import Path

import pytest

import iris.agent_hello
from iris.agent_hello import main
from iris.config import PROJECT_ROOT, SKILLS_FOLDER
from iris.harness.database import DatabaseError
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.prompt_loader import load_system_prompt
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.kept import Kept
from iris.skills import read_skill, with_skills
from iris.tools.remember import KINDS
from iris.verification.goal import with_marker
from iris.workspace.workspace import Workspace
from tests.modes import own_folders, write_mode, write_skill

SEARCH = ("search_web", {"query": "python"})
NOTE = ("save_note", {"content": "Buy milk"})
MESSAGE = ("send_message", {"to": "marta", "text": "Arrivo alle 8"})


@pytest.fixture(autouse=True)
def fixed(tmp_path, monkeypatch, fake_provider):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def script(monkeypatch):
    def install(*steps):
        provider = ScriptedProvider(steps)
        monkeypatch.setattr(iris.agent_hello, "create_provider", lambda settings: provider)
        return provider

    return install


@pytest.fixture
def ask(monkeypatch):
    asked = []

    def fake(description):
        asked.append(description)
        return True

    monkeypatch.setattr(iris.agent_hello, "ask_on_terminal", fake)
    return asked


def offered(provider, request=0):
    return [t["function"]["name"] if "function" in t else t["name"] for t in provider.requests[request][1]]


def soul(name="SOUL.md"):
    return load_system_prompt(str(PROJECT_ROOT / name))


def personal_prompt():
    skills = [read_skill(name, SKILLS_FOLDER) for name in ("journal", "shopping-list")]
    return with_skills(soul(), skills)


def two_steps():
    return [calls(SEARCH), calls(NOTE), answer("All done.")]


def test_task_completed(script, ask, capsys):
    script(*two_steps())
    assert main(["Search and note"]) == 0
    assert capsys.readouterr().out == "All done.\n"


def test_lines_of_a_run(script, ask, capsys):
    script(*two_steps())
    main(["Search and note"])
    err = capsys.readouterr().err
    lines = err.splitlines()
    assert lines[:4] == [
        "turn 1: search_web done",
        "turn 2: save_note done",
        "turn 3: answer",
        "stop: completed",
    ]
    assert "[effects, simulated and kept on this computer]" in lines
    assert any(line.startswith("  note ") and "Buy milk" in line for line in lines)


def test_run_stopped_by_a_limit(script, ask, capsys):
    script(calls(SEARCH))
    assert main(["--max-turns", "2", "Search"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("I stopped before finishing: the limit of 2 turns")
    assert "stop: max_turns (limit of 2 turns)" in captured.err
    assert captured.err.count("search_web done") == 2


def test_provider_fails_at_second_request(script, ask, capsys):
    script(calls(SEARCH), ProviderError("boom"))
    assert main(["Search"]) == 1
    captured = capsys.readouterr()
    assert "the model could not be reached" in captured.out
    assert "stop: error (boom)" in captured.err


def test_provider_fails_at_first_request(script, ask, capsys):
    script(ProviderError("down"))
    assert main(["Search"]) == 1
    captured = capsys.readouterr()
    assert "No action was taken." in captured.out
    assert "[no effects]" in captured.err
    assert "stop: error (down)" in captured.err


def test_invalid_limit(script, ask, capsys):
    provider = script(answer("x"))
    assert main(["--max-turns", "0", "Search"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ") and len(err.splitlines()) == 1
    assert provider.requests == []


def test_missing_request_is_a_usage_error(script):
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2


def test_trace(script, ask, capsys):
    script(*two_steps())
    main(["--trace", "Search and note"])
    captured = capsys.readouterr()
    assert captured.out == "All done.\n"
    start = captured.err.index("{")
    data, _ = json.JSONDecoder().raw_decode(captured.err[start:])
    assert data["stop_reason"] == "completed"
    assert len(data["turns"]) == 3
    assert {"run_id", "usage", "started_at", "ended_at"} <= data.keys()
    names = [[c["name"] for c in t["proposed_calls"]] for t in data["turns"]]
    assert names == [["search_web"], ["save_note"], []]
    for turn in data["turns"]:
        ids = [c["id"] for c in turn["proposed_calls"]]
        assert [r["call_id"] for r in turn["results"]] == ids
        assert all(r["error"] is None for r in turn["results"])
    assert data["turns"][2]["message"] == "All done."


def test_trace_escapes_control_characters(script, ask, capsys):
    script(*two_steps()[:2], answer("a\u202eb\x85c"))
    main(["--trace", "Search and note"])
    err = capsys.readouterr().err
    assert "\u202e" not in err and "\x85" not in err
    assert "\\u202e" in err and "\\u0085" in err


def test_verbose_prints_run_id(script, ask, capsys):
    script(*two_steps())
    main(["--verbose", "Search and note"])
    err = capsys.readouterr().err
    assert err.startswith("[provider=")
    assert "[run_id=" in err


def test_deny_without_asking(script, ask, capsys):
    script(calls(MESSAGE), answer("ignored"))
    assert main(["--nega", "Tell Marta"]) == 0
    captured = capsys.readouterr()
    assert ask == []
    assert "stop: denied" in captured.err
    assert "[no effects]" in captured.err


def test_deny_without_asking_leaves_the_file_to_be_replaced(script, ask, capsys):
    path = Workspace.for_user("local").folder / "appunti.md"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"my notes\n")
    script(calls(("write_file", {"path": "appunti.md", "content": "new notes\n"})), answer("ignored"))
    assert main(["--nega", "--trace", "Rewrite my notes"]) == 0
    err = capsys.readouterr().err
    data, _ = json.JSONDecoder().raw_decode(err[err.index("{") :])
    assert [r["error"] for r in data["turns"][0]["results"]] == ["DENIED"]
    assert ask == [] and "stop: denied" in err
    assert path.read_bytes() == b"my notes\n"


def test_call_proposed_after_a_denial_is_shown_as_not_run(script, ask, capsys):
    script(calls(MESSAGE), calls(MESSAGE))
    assert main(["--nega", "Tell Marta"]) == 0
    err = capsys.readouterr().err
    assert "turn 1: send_message denied" in err
    assert "turn 2: send_message not run" in err
    assert "failed" not in err


READ = ("read_archive", {"ref": "arc-9"})


def test_first_request_offers_nineteen_tools_and_reading_asks_nobody(script, ask):
    provider = script(calls(READ), answer("Done."))
    assert main(["Read it"]) == 0
    names = offered(provider)
    assert len(names) == 19
    assert names[-14:] == [
        "read_archive", "read_document", "crea_documento",
        "ls", "glob", "grep", "read_file", "write_file", "edit_file", "delete_file", "write_todos",
        "remember", "update_profile", "load_skill",
    ]
    assert ask == []


def test_large_result_is_archived_at_the_configured_size_and_read_back(script, ask, monkeypatch):
    # About 900 tokens: over the configured threshold, under the default one.
    monkeypatch.setenv("IRIS_MAX_TOOL_RESULT_TOKENS", "600")
    monkeypatch.setattr("iris.tools.search_web.search", lambda query: ["x" * 2600 + "THE-END"])
    provider = script(
        calls(SEARCH), calls(("read_archive", {"ref": "arc-1", "offset": 10})), answer("Done.")
    )
    assert main(["Search"]) == 0
    excerpt = provider.requests[1][0][-1]["content"]
    assert excerpt.startswith("[archived result arc-1: ")
    assert "THE-END" not in excerpt
    portion = provider.requests[2][0][-1]["content"]
    assert "THE-END" in portion.replace("\n", "")


def test_first_request_is_the_identity_then_the_dated_request(script, ask):
    provider = script(answer("Done."))
    assert main(["Search"]) == 0
    identity, request = provider.requests[0][0]
    assert identity == {"role": "system", "content": personal_prompt()}
    assert request["role"] == "user"
    assert re.fullmatch(
        r"Current date and time: [A-Z][a-z]+day \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d\n\nSearch",
        request["content"],
    )


def test_context_over_budget(script, ask, capsys, monkeypatch):
    monkeypatch.setenv("IRIS_CONTEXT_MAX_TOKENS", "10")
    provider = script(answer("unused"))
    assert main(["Search"]) == 1
    captured = capsys.readouterr()
    assert provider.requests == []
    assert "stop: error (context budget of 10 tokens exceeded: about " in captured.err
    assert captured.out.startswith("I stopped before finishing: the context does not fit its budget.")


def three_steps():
    return [calls(SEARCH), calls(NOTE), answer("All done.")]


def test_verbose_shows_the_context_measures(script, ask, capsys):
    script(*three_steps())
    main(["--verbose", "Search and note"])
    lines = capsys.readouterr().err.splitlines()
    per_request = [line for line in lines if line.startswith("[context ")]
    assert len(per_request) == 3
    assert re.fullmatch(r"\[context 1: about \d+ tokens, 0 reused\]", per_request[0])
    assert per_request[2].startswith("[context 3: about ")
    assert any(
        re.fullmatch(
            r"\[context: 3 requests, peak about \d+ tokens, total about \d+; "
            r"0 compactions, 0 restarts, summaries 0\+0 tokens\]",
            line,
        )
        for line in lines
    )


def test_trace_holds_the_measures(script, ask, capsys):
    script(*three_steps())
    main(["--trace", "Search and note"])
    err = capsys.readouterr().err
    data, _ = json.JSONDecoder().raw_decode(err[err.index("{") :])
    assert len(data["context"]["requests"]) == 3
    assert {"peak", "total", "compactions", "restarts", "summaries"} <= data["context"].keys()
    assert {"run_id", "usage", "started_at", "ended_at", "turns", "stop_reason"} <= data.keys()


def test_no_context_line_by_default(script, ask, capsys):
    script(*three_steps())
    main(["Search and note"])
    assert "context" not in capsys.readouterr().err


def test_log_handlers_and_levels_are_restored(script, ask):
    names = ["iris.harness.tool_turn", "iris.harness.context_manager"]
    before = [(logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names]
    script(*three_steps())
    main(["--verbose", "Search and note"])
    after = [(logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names]
    assert after == before


BIG = "word " * 500  # about 870 tokens of result per Turn, under the archiving threshold
SUMMARY_TEXT = "short"


class SummaryProvider(ScriptedProvider):
    """A scripted provider that also answers, or fails, the requests made without Tools."""

    def __init__(self, steps, summary=None):
        super().__init__(steps)
        self.summary = summary or answer(SUMMARY_TEXT)
        self.summary_requests = []

    def complete(self, messages, tools=None):
        if tools is None:
            self.summary_requests.append(messages)
            if isinstance(self.summary, ProviderError):
                raise self.summary
            return self.summary
        return super().complete(messages, tools)


@pytest.fixture
def context(monkeypatch, script):
    monkeypatch.setattr("iris.tools.search_web.search", lambda query: [BIG])

    def install(budget, share, *steps, summary=None, **env):
        monkeypatch.setenv("IRIS_CONTEXT_MAX_TOKENS", str(budget))
        monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", str(share))
        monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
        provider = SummaryProvider(steps, summary)
        monkeypatch.setattr(iris.agent_hello, "create_provider", lambda settings: provider)
        return provider

    return install


def searches(count):
    return [*[calls(SEARCH)] * count, answer("All done.")]


def test_compaction_is_shown_only_with_verbose(context, ask, capsys):
    provider = context(6000, 0.3, *searches(3))
    assert main(["Search"]) == 0
    err = capsys.readouterr().err
    assert provider.summary_requests
    assert "compaction:" not in err and "[context" not in err
    context(6000, 0.3, *searches(3))
    assert main(["--verbose", "Search"]) == 0
    err = capsys.readouterr().err
    assert re.search(r"^\[compaction: \d+ messages archived as arc-\d+, summary of about \d+ tokens\]$", err, re.M)
    assert re.search(r"^\[context: 4 requests, .*; [1-9]\d* compactions, 0 restarts, summaries [1-9]", err, re.M)


def test_restart_is_shown_once_by_default(context, ask, capsys):
    context(7340, 1, *searches(5))
    assert main(["Search"]) == 0
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if "restart:" in line]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[restart: the conversation goes on from a clean context; details may now be only in "
        r"the archive \(arc-\d+\)\]",
        lines[0],
    )
    assert "compaction:" not in err and "[context" not in err


def test_restart_in_the_measures_and_the_trace(context, ask, capsys):
    context(7340, 1, *searches(5))
    assert main(["--verbose", "--trace", "Search"]) == 0
    err = capsys.readouterr().err
    assert re.search(r"; 0 compactions, 1 restarts, summaries", err)
    data, _ = json.JSONDecoder().raw_decode(err[err.index("{") :])
    assert data["context"]["restarts"] == 1


def test_failed_summary_is_one_line_and_the_run_goes_on(context, ask, capsys):
    context(6000, 0.3, calls(SEARCH), answer("All done."), summary=ProviderError("down"))
    assert main(["Search"]) == 0
    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if "not summarised" in line]
    assert len(lines) == 1 and lines[0].startswith("[the conversation was not summarised: ")
    assert captured.out == "All done.\n"


def test_limits_warning_when_the_threshold_is_above_half_the_budget(script, ask, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("IRIS_CONTEXT_MAX_TOKENS", "4670")
    monkeypatch.setenv("IRIS_MAX_TOOL_RESULT_TOKENS", "2500")
    (tmp_path / "identity.md").write_text("You are IRIS.")  # the real one does not fit with the Tools
    script(answer("Done."))
    assert main(["--identity", str(tmp_path / "identity.md"), "Search"]) == 0
    err = capsys.readouterr().err
    warning = (
        "iris: warning: IRIS_MAX_TOOL_RESULT_TOKENS (2500) is above half of "
        "IRIS_CONTEXT_MAX_TOKENS (4670): one result may fill the context"
    )
    assert err.splitlines().count(warning) == 1
    assert err.index(warning) < err.index("turn 1")


def test_no_limits_warning_at_4000_or_by_default(script, ask, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("IRIS_CONTEXT_MAX_TOKENS", "4000")
    modes, _ = own_folders(monkeypatch, tmp_path)  # one Tool: those of the real Modes do not fit
    identity = tmp_path / "identity.md"
    identity.write_text("You are IRIS.")
    write_mode(modes, "personal", identity=str(identity), tools=["recall"])
    script(answer("Done."))
    assert main(["Search"]) == 0
    monkeypatch.delenv("IRIS_CONTEXT_MAX_TOKENS")
    script(answer("Done."))
    assert main(["Search"]) == 0
    assert "warning" not in capsys.readouterr().err


def test_handlers_and_levels_are_restored_without_verbose(context, ask):
    names = ["iris.harness.tool_turn", "iris.harness.context_manager"]
    before = [(logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names]
    context(5300, 1, *searches(5))
    main(["Search"])
    after = [(logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in names]
    assert after == before


NAMES = ["iris.harness.tool_turn", "iris.harness.context_manager"]


def logger_state():
    return [
        (logging.getLogger(n).handlers[:], logging.getLogger(n).level, logging.getLogger(n).propagate)
        for n in NAMES
    ]


@pytest.fixture
def root_handler():
    handler = logging.StreamHandler(sys.stderr)
    logging.getLogger().addHandler(handler)
    yield handler
    logging.getLogger().removeHandler(handler)


@pytest.mark.parametrize("verbose", [[], ["--verbose"]])
def test_restart_and_failed_summary_lines_are_printed_once_with_a_root_handler(
    context, ask, capsys, root_handler, verbose
):
    context(7340, 1, *searches(5))
    assert main([*verbose, "Search"]) == 0
    err = capsys.readouterr().err
    assert err.count("restart: the conversation goes on") == 1
    context(6000, 0.3, calls(SEARCH), answer("All done."), summary=ProviderError("down"))
    assert main([*verbose, "Search"]) == 0
    err = capsys.readouterr().err
    assert err.count("the conversation was not summarised") == 1


def test_logger_state_is_restored_when_the_run_raises(script, ask, monkeypatch):
    from iris.config import ConfigError

    class Failing:
        def complete(self, messages, tools=None):
            raise ConfigError("no sign-in")

    monkeypatch.setattr(iris.agent_hello, "create_provider", lambda settings: Failing())
    before = logger_state()
    assert main(["--verbose", "Search"]) == 1
    assert logger_state() == before


# Files attached

MEDIA = PROJECT_ROOT / "tests" / "fixtures" / "media"


def images_of(messages):
    return [p for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]


def test_a_photo_with_the_request(script, ask, capsys):  # AC1
    reminders = [
        ("set_reminder", {"text": f"{what} (da appunti.png)", "due_at": "2027-01-20T10:00:00+01:00"})
        for what in ("Pane", "Marta", "Relazione")
    ]
    provider = script(calls(*reminders), answer("Tre promemoria."))
    assert main(["--allegato", str(MEDIA / "appunti.png"), "Salva le attività"]) == 0
    first = provider.requests[0][0]
    (image,) = images_of(first)
    assert image["mime_type"] == "image/png" and image["data"].startswith(b"\x89PNG")
    assert first[-1]["content"][1]["text"].startswith("[image: appunti.png; if asked to save")
    err = capsys.readouterr().err
    assert "[attached: appunti.png]" in err and err.count("(da appunti.png)") == 3


def test_a_pdf_attached_is_read_with_the_tool(script, ask):
    read = ("read_document", {"path": "allegati/lineare.pdf"})
    provider = script(calls(read), answer("Letto."))
    assert main(["--allegato", str(MEDIA / "lineare.pdf"), "Riassumi"]) == 0
    assert 'path "allegati/lineare.pdf"' in provider.requests[0][0][-1]["content"]
    assert json.loads(provider.requests[1][0][-1]["content"])["source"] == "lineare.pdf"


@pytest.mark.parametrize("wrong", ["missing", "text", "five"])
def test_what_cannot_be_attached_stops_before_any_request(script, ask, capsys, tmp_path, wrong):
    (tmp_path / "a.txt").write_text("ciao")
    given = {"missing": ["manca.png"], "text": ["a.txt"], "five": [str(MEDIA / "appunti.png")] * 5}[wrong]
    provider = script(answer("no"))
    assert main([part for name in given for part in ("--allegato", name)] + ["Ciao"]) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("iris: ") and provider.requests == []
    assert wrong == "five" or given[0] in err[0]


PDF = ("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": "riepilogo"})
CREATED = "[files of the workspace, real files on this computer]"


def document() -> Path:
    """Where `PDF` writes, for the Owner and the folder of the test."""
    return Workspace.for_user("local").folder / "riepilogo.pdf"


def test_a_document_of_a_run(script, ask, capsys):
    script(calls(PDF), answer("È in riepilogo.pdf."))
    assert main(["Prepara il riepilogo"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "È in riepilogo.pdf.\n"
    assert captured.err.splitlines()[-2:] == [CREATED, f"  {document()}: created"]
    assert "simulated" not in captured.err and "[no effects]" not in captured.err
    assert document().is_file() and ask == []


def test_a_document_refused(script, ask, capsys):
    hidden = ("crea_documento", {**PDF[1], "nome": ".riepilogo"})
    script(calls(hidden), answer("Non è stato creato."))
    assert main(["Prepara il riepilogo"]) == 0
    err = capsys.readouterr().err
    assert "turn 1: crea_documento failed" in err
    assert CREATED not in err and "[no effects]" in err


@pytest.mark.parametrize("end", [ProviderError("boom"), KeyboardInterrupt()], ids=["error", "interrupted"])
def test_a_document_of_a_run_that_does_not_end_is_told(script, ask, capsys, end):
    provider = script(calls(PDF), answer("never given"))
    real = provider.complete

    def complete(messages, tools=None):
        response = real(messages, tools)
        if len(provider.requests) == 2:
            raise end
        return response

    provider.complete = complete
    if isinstance(end, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            main(["Prepara il riepilogo"])
    else:
        assert main(["Prepara il riepilogo"]) == 1
    assert len(provider.requests) == 2
    err = capsys.readouterr().err
    assert f"{CREATED}\n  {document()}: created\n" in err and "[no effects]" not in err


def test_a_document_is_told_when_the_effects_are_not_known(script, ask, capsys, monkeypatch):
    real, taken = Kept.snapshot, []

    def once(kept):
        if taken:
            raise DatabaseError("locked")
        taken.append(True)
        return real(kept)

    monkeypatch.setattr(Kept, "snapshot", once)
    script(calls(PDF), answer("Fatto."))
    assert main(["Prepara il riepilogo"]) == 0
    err = capsys.readouterr().err
    assert f"iris: the effects are not known: locked\n{CREATED}\n  {document()}: created\n" in err


def test_what_was_done_to_each_file_is_listed_once(script, capsys, monkeypatch):
    workspace = Workspace.for_user("local")
    for name in ("b.md", "c.md", "d.md"):
        workspace.create(name, b"vecchio\n")
    monkeypatch.setattr(iris.agent_hello, "ask_on_terminal", lambda question: "deletes d.md" not in question)
    script(
        calls(("write_file", {"path": "a.md", "content": "uno due\n"})),
        calls(("edit_file", {"path": "a.md", "old": "uno", "new": "1"})),
        calls(("edit_file", {"path": "a.md", "old": "due", "new": "2"})),
        calls(("write_file", {"path": "b.md", "content": "nuovo\n"})),
        calls(("delete_file", {"path": "c.md"})),
        calls(("delete_file", {"path": "d.md"})),
        answer("Fatto."),
    )

    assert main(["Riordina"]) == 0

    err = capsys.readouterr().err
    folder = workspace.folder
    assert err.endswith(
        f"{CREATED}\n  {folder / 'a.md'}: created and changed\n"
        f"  {folder / 'b.md'}: replaced\n  {folder / 'c.md'}: deleted\n"
    )
    assert "[no effects]" not in err and (folder / "d.md").is_file()


# The Mode of the command

SHIPPED = ["personal", "professional"]


def said(provider):
    """Every text of every request."""
    return "\n".join(str(m["content"]) for messages, _ in provider.requests for m in messages)


def test_a_skill_is_loaded_only_when_asked_for(script, ask, capsys):  # AC3, AC4
    instructions = read_skill("shopping-list", SKILLS_FOLDER).instructions
    provider = script(calls(("load_skill", {"name": "shopping-list"})), answer("Done."))
    assert main(["Fammi la lista della spesa"]) == 0
    assert "load_skill done" in capsys.readouterr().err
    first, second = provider.requests
    assert not any(instructions in m["content"] for m in first[0])
    assert second[0][-1]["content"].startswith(instructions)
    assert ask == []


def test_a_request_that_needs_no_skill_holds_no_instructions(script, ask, tmp_path, monkeypatch):  # AC4
    modes, skills = own_folders(monkeypatch, tmp_path)
    lines = ["Prima riga del metodo.", "Seconda riga del metodo."]
    write_skill(skills, "packing", instructions="\n".join(lines))
    write_mode(modes, "personal", identity="SOUL.md", skills=["packing"], tools=["search_web"])
    provider = script(calls(SEARCH), answer("Done."))
    assert main(["Search"]) == 0
    assert "- packing: " in provider.requests[0][0][0]["content"]
    assert len(provider.requests) == 2
    assert not any(line in said(provider) for line in lines)


def test_a_tool_the_mode_does_not_list_is_not_offered(script, ask, tmp_path, monkeypatch, capsys):
    modes, _ = own_folders(monkeypatch, tmp_path)
    write_mode(modes, "quiet", identity="SOUL.md", tools=["recall"])
    provider = script(calls(MESSAGE), answer("Done."))
    assert main(["--mode", "quiet", "Tell Marta"]) == 0
    assert offered(provider) == ["recall", "read_archive"]
    assert ask == []
    assert "[no effects]" in capsys.readouterr().err


class Marked(LLMProvider):
    """A model that does what the Identity says: its answer holds the marker found in it."""

    def __init__(self):
        self.systems = []

    def complete(self, messages, tools=None):
        self.systems.append(messages[0]["content"])
        return answer(f"{re.search('PERSONALE|UFFICIO', messages[0]['content'])[0]} done")


def test_two_modes_two_answers(tmp_path, monkeypatch, capsys):  # AC5
    modes, _ = own_folders(monkeypatch, tmp_path)
    write_mode(modes, "home", identity="tests/fixtures/identity_a.md")
    write_mode(modes, "office", identity="tests/fixtures/identity_b.md")
    model = Marked()
    monkeypatch.setattr(iris.agent_hello, "create_provider", lambda settings: model)
    for mode, marker in (("home", "PERSONALE"), ("office", "UFFICIO")):
        assert main(["--mode", mode, "Ciao"]) == 0
        assert capsys.readouterr().out == f"{marker} done\n"
    home, office = model.systems
    assert "PERSONALE" in home and "UFFICIO" not in home
    assert "UFFICIO" in office and "PERSONALE" not in office


@pytest.mark.parametrize("mode", SHIPPED)
def test_a_message_is_approved_in_both_modes(script, ask, mode):
    script(calls(MESSAGE), answer("Sent."))
    assert main(["--mode", mode, "Tell Marta"]) == 0
    assert len(ask) == 1


def keep(script, mode, memory, fact):
    script(
        calls(("remember", {"content": memory, "kind": KINDS[0]}), ("update_profile", {"stable_facts": [fact]})),
        answer("Kept."),
    )
    assert main(["--mode", mode, "Remember"]) == 0


def look_up(script, mode):
    provider = script(calls(("recall", {"query": "Marta"})), answer("Found."))
    assert main(["--mode", mode, "What do you know?"]) == 0
    return provider


@pytest.mark.parametrize("written, asked", [SHIPPED, SHIPPED[::-1]])
def test_the_memory_is_the_same_in_both_modes(script, ask, written, asked):  # AC9
    keep(script, written, "Marta prefers tea", "Lives in Valencia")
    provider = look_up(script, asked)
    assert any("Lives in Valencia" in m["content"] for m in provider.requests[0][0])
    assert "Marta prefers tea" in provider.requests[1][0][-1]["content"]


@pytest.mark.parametrize("first, second", [SHIPPED, SHIPPED[::-1]])
def test_owners_stay_apart_in_both_modes(script, ask, monkeypatch, first, second):  # AC9
    kept = {"anna": ("Marta prefers tea", "Lives in Valencia"), "bruno": ("Marta owes a book", "Lives in Torino")}
    for (owner, facts), mode in zip(kept.items(), (first, second)):
        monkeypatch.setenv("IRIS_USER", owner)
        keep(script, mode, *facts)
    for owner, other in (("anna", "bruno"), ("bruno", "anna")):
        monkeypatch.setenv("IRIS_USER", owner)
        for mode in SHIPPED:
            seen = said(look_up(script, mode))
            assert all(text in seen for text in kept[owner])
            assert not any(text in seen for text in kept[other])


def test_the_mode_comes_from_the_env_file(script, ask, tmp_path, capsys):  # AC6
    (tmp_path / ".env").write_text("IRIS_MODE=professional\n", encoding="utf-8")
    provider = script(answer("Done."))
    assert main(["--verbose", "Hi"]) == 0
    assert provider.requests[0][0][0]["content"].startswith(soul("SOUL.professional.md"))
    assert " mode=professional identity=SOUL.professional.md]" in capsys.readouterr().err.splitlines()[0]


def test_the_option_wins_over_the_environment(script, ask, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "professional")
    provider = script(answer("Done."))
    assert main(["--mode", "personal", "--verbose", "Hi"]) == 0
    assert provider.requests[0][0][0]["content"] == personal_prompt()
    assert " mode=personal identity=SOUL.md]" in capsys.readouterr().err.splitlines()[0]


def test_the_marker_of_the_verification_comes_after_the_skills(script, ask):
    provider = script(answer("Done."))
    assert main(["--verify", "Hi"]) == 0
    assert provider.requests[0][0][0]["content"] == with_marker(personal_prompt())


@pytest.mark.parametrize("name", ["ufficio", "../segreti"])
def test_a_mode_that_is_not_there(script, ask, capsys, name):
    provider = script(answer("x"))
    assert main(["--mode", name, "Hi"]) == 1
    captured = capsys.readouterr()
    [line] = captured.err.splitlines()
    assert line.startswith("iris: ") and name in line and captured.out == ""
    if name == "ufficio":
        assert "personal" in line and "professional" in line
    assert provider.requests == []


def test_a_mode_with_a_skill_that_cannot_be_read(script, ask, tmp_path, monkeypatch, capsys):
    modes, skills = own_folders(monkeypatch, tmp_path)
    write_skill(skills, "packing", front="name: packing")
    write_mode(modes, "personal", identity="SOUL.md", skills=["packing"])
    provider = script(answer("x"))
    assert main(["Hi"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line == "iris: skills/packing/SKILL.md: description: missing"
    assert provider.requests == []
