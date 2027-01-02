# iris-app: instructions for coding agents

Python code repo of IRIS. Specs, ADRs and the roadmap live in the orchestrator repo, not here.
Everything written here (code, comments, docs, commits) is in English. Italian, what the person
reads in the page, is written only in `iris/web/texts.py`, `iris/web/static/index.html` and the
demo of the page (`iris/demo_pagina.py`), with these exceptions: `UNDATED` of `iris/rag/citations.py`, which the course fixes, and three names of the Attachments, the folder `allegati/`, the option `--allegato` and the file name `allegato`; `crea_documento` with its arguments `formato` and `nome`, and the folder `lavoro`; the words of the file of the Plan (`iris/planning/todos.py`); the evaluation cases (`evals/`) and the example data of the
demos and tests are in Italian too, as the person's requests are.

## Commands

```bash
python3 -m venv .venv                  # where ensurepip is missing or python3 is 3.14 (3.14.4 crashes at random on the dev host): uv venv --seed --python 3.13 .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q          # unit tests, no network
.venv/bin/python -m pytest -m live     # live tests, real model: only on request
.venv/bin/python -m iris.llm_hello "Chi sei?"    # run (needs OPENAI_API_KEY, or for IRIS_PROVIDER=anthropic ANTHROPIC_API_KEY / an `ant auth login` sign-in); --verbose, --model, --identity
.venv/bin/python -m iris.structured_hello "Ricordami di chiamare Marta"   # validated JSON answer (same credentials); --verbose, --model, --identity, --max-attempts
.venv/bin/python -m iris.tools_hello "Scrivi a Marta che arrivo alle 8"   # one Turn with tools and approval (same credentials); --verbose, --model, --identity, --nega; asks on the terminal before a critical call
.venv/bin/python -m iris.agent_hello "Cerca notizie su Python e salvale in una nota"   # one Run of the agent loop (same credentials); progress, stop reason and effects on stderr; --verbose, --mode, --model, --identity, --nega, --max-turns, --max-seconds, --max-tokens, --trace, --allegato FILE; exit 1 only when the Run stops as error
.venv/bin/python -m iris.chat            # a Conversation at the terminal, one Run per line (same credentials); answers on stdout, the rest on stderr; !text protects a message, /attach file, /context, /memory, /save name, /saved, /exit; --resume NAME, --verbose, --mode, --model, --identity, --nega, --max-turns, --max-seconds, --max-tokens, --budget; Ctrl-C ends it with exit 0, but only denies at the approval question
.venv/bin/python -m iris.web             # the same Conversation in a local page, http://localhost:8700 (same credentials); only the address on stdout; critical calls asked in the page; `Impostazioni` changes the Mode, a choice kept for the Owner that `--mode` and `IRIS_MODE` win over; --port, --verbose, --mode, --model, --identity, --max-turns, --max-seconds, --max-tokens, --budget; Ctrl-C ends it with the effects and exit 0
.venv/bin/python -m iris.demo_pagina    # the page with a simulated model, no key, no network, http://localhost:8700, with both Modes; among its requests a file written, replaced and deleted and a task with a Plan, in a temporary folder; --port; Ctrl-C ends it with exit 0
.venv/bin/python -m iris.demo_recupero  # correction loop demo, no key, no network; also: esempi, esaurito
.venv/bin/python -m iris.demo_strumenti  # tools turn demo, no key, no network; also: approva, lettura, errore, segnaposto, chiedi
.venv/bin/python -m iris.demo_ciclo  # agent loop demo, no key, no network; also: limite, diniego, errore, tempo, costo, chiedi
.venv/bin/python -m iris.demo_contesto  # context demo, no key, no network: compaction off and on, one table (also written in docs/context.md); also: archivio, ripartenza, budget
.venv/bin/python -m iris.demo_modi  # the two Modes, no key, no network: what the model receives in each, nothing read or written
.venv/bin/python -m iris.demo_memoria  # memory demo, no key, no network, on a new temporary file; also: selettiva, utenti, ripresa
.venv/bin/python -m iris.rag.ingest     # index the documents of documenti/ (needs OPENAI_API_KEY, sends the texts to OpenAI: only on request); FILE ... for these only, --anew for everything again; pages of PDFs and images go to the model, at most --max-pages (50)
.venv/bin/python -m iris.rag.compare_chunking evals/chunking/documenti --questions evals/chunking/domande.jsonl --transcriptions evals/chunking/letture.json  # chunkings compared on tables, simulated, no key; --policy strategy:size:overlap, at least two; --live, without --transcriptions, asks the real model and embeddings: only on request
.venv/bin/python -m iris.demo_conoscenza  # documents demo, no key, no network; also: citazione, assente, versioni
.venv/bin/python -m iris.demo_file    # file Tools and Plan demo, no key, no network, in a temporary folder; no argument
.venv/bin/python -m iris.demo_multimodale  # the two Readings of a document, no key, no network; also: cartella, documenti, citazioni
.venv/bin/python -m iris.runtime.telemetry  # what the recorded runs did and cost, no key; --days N, or the start of a run id for its trace
.venv/bin/python -m iris.demo_verifica budget  # run budget demo, no key, no network; also: percorso, completamento
.venv/bin/python -m iris.runtime.verification  # the evaluation suite, simulated model, no key; --dir, --minimal (the minimal harness), --trace RUN; --live asks the real model: only on request
.venv/bin/python -m iris.runtime.compare_harness  # tokens of the Context on both harnesses, simulated, no key; writes docs/harness-migration.md, or --out FILE
.venv/bin/python -m iris.mock_backend   # mock store determinism check, no key
```

Configuration: `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`, or an `ant auth login` sign-in, for
`IRIS_PROVIDER=anthropic`), `IRIS_MODEL` (defaults per provider: `gpt-6-luna` for `openai`,
`claude-opus-5-5` for `anthropic`), `IRIS_MODE` (default `personal`: the file of `modes/` with the Identity, the Skills and the Tools), `IRIS_IDENTITY` (default: the Identity of the Mode, which it replaces alone), `IRIS_PROVIDER` (default
`openai`), `IRIS_MAX_TURNS` (default 8), `IRIS_MAX_SECONDS` and `IRIS_MAX_TOKENS` (default none), the
limits of an agent run (whole numbers above 0, else `ConfigError`); `IRIS_CONTEXT_MAX_TOKENS` (default 100000, the budget of one request) and
`IRIS_MAX_TOOL_RESULT_TOKENS` (default 2000, at least 500, the size above which a Tool result is archived); `IRIS_COMPACT_THRESHOLD` (default 0.8, a number from 0 to 1: the share of the budget above which the older conversation is to be summarised; 1 = off) and
`IRIS_KEEP_RECENT` (default 6, a whole number 0 or more: the latest messages kept as they are); `load_settings` takes the override key `context_max_tokens`, and
`context_policy(settings)` builds the `ContextPolicy`; `IRIS_DB` (default `data/iris.sqlite3` in the project) and `IRIS_USER` (default `local`): the file and the Owner of what is kept; `IRIS_BUDGET_MAX_TOKENS`, `IRIS_BUDGET_MAX_COST` (dollars) and `IRIS_PRICES` (`model=input/output,...`, dollars per million tokens), all unset by default: the budget of each run; `IRIS_DOCS` (default `documenti/`), `IRIS_INDEX` (default `data/knowledge/`), `IRIS_EMBEDDING_MODEL` (default `text-embedding-3-small`) and `IRIS_RETRIEVAL_MIN_SCORE` (default 0.3, from -1 to 1): the documents; `IRIS_FILES` (default `data/files/`) and `IRIS_READINGS` (default `data/readings/`): the files IRIS reads and writes, among them the Attachments and the Created documents, and the pages transcribed; `IRIS_WEB_SEARCH` (`simulated` by default, or `openai`): the search of `search_web`; `IRIS_RULED_TABLES` (`visual` by default, or `text`): how the automatic choice of the Reading takes a PDF with ruled tables; precedence CLI > environment > `.env` > default;
an empty value counts as unset. See `README.md`.

## Rules

- The page has no build: `iris/web/static/` holds `index.html` (every word of the page), `style.css`
  (every colour, once for each theme), `theme.js` (runs first; the only one that uses
  `localStorage`), `shell.js` (menu, address and title of the views) and `app.js` (the state of the
  Conversation). To make an entry of the menu available: turn its `<span class="entry off">` into
  `<a class="entry" href="#name" data-entry="name">`, add `<section data-view="name"
  data-title="...">` with a `.scroll` inside, and draw it in `app.js`; `shell.js` finds both.
- Tests never hit the network. Use `tests/fakes.py` (`FakeProvider`) or an injected fake client. But for the live ones they
  never read the `.env` of the project, nor do the programs they start (`tests/project_env.py`).
- Live runs only on request. Record every run in `docs/live-runs.md`, failures included; never
  retry a failed run until it passes (a new attempt is a new row).
- Runtime dependencies are limited to `openai`, `anthropic` (ADR-0003), `pydantic` v2 (ADR-0004:
  domain schemas and output validation), `jsonschema` (ADR-0005: tool arguments), `fastapi` and
  `uvicorn` (ADR-0009: the page of `iris.web`), `pyyaml` (ADR-0021: the front matter of the Skills), `langchain` and `langgraph` (ADR-0014: the loop), `deepagents` (ADR-0020: its frame) and `chromadb` (ADR-0015: the index of the documents) at exact
  versions, `pdfplumber`, with the `pypdfium2` it brings, and `pillow` (ADR-0017: PDFs and images), `reportlab`, `python-docx` and `markdown-it-py` (ADR-0019: the documents created); development ones to `pytest` and `httpx2`, which the
  test client of the server needs. No dotenv, no other agent framework.
- Only `iris/harness/agent.py` (the minimal harness, and the Run on both) and `iris/harness/deep_agent.py` (the complete one,
  deepagents, on which the loop runs) import the framework, and `AgentLoop.run` is the only way in. The parts of deepagents
  stay off until a slice needs one. The model is
  reached through `LLMProvider`, so every Provider works in the loop; calls are handled in `after_model`, in
  the thread of the caller, never in `wrap_tool_call`, which the framework runs in several threads. Its
  tracing stays off in the code. An upgrade is a change of its own, proven by `tests/test_loop.py`,
  `tests/test_deep_agent.py`, `tests/test_equivalence.py`, whose recorded outcomes are never rewritten to make it pass, and by the
  measure of `iris.runtime.compare_harness`.
- Modes and Skills (Skills: ADR-0021): only `iris/modes.py` opens a Mode, that is turns its name into the prompt, the Skills
  and the Tools (`open_mode`, `list_modes`); a command calls `Mode.equip` on its registry before it makes the gate and
  the Context. A Mode never touches Owner, memory, Approval, Risk levels or limits. A new Tool goes into `KNOWN_TOOLS`
  (`iris/tools/__init__.py`), and into the files of `modes/` that are to offer it. Only `iris/skills/` imports YAML, with
  `safe_load`; nothing a Skill holds is run, and what the model writes is never used as a path. `iris/config/` imports
  none of `iris.modes`, `iris.skills`, `iris.tools`. The four sections the shipped Identities share word for word (Rules,
  Boundaries, What to remember, What you cannot do yet) change together.
- Files of the Workspace (ADR-0022, ADR-0023): `build_registry(..., workspace=None, on_file=None)`
  (`iris/tools/__init__.py`) registers `crea_documento`, the seven file Tools (`ls`, `glob`, `grep`, `read_file`,
  `write_file`, `edit_file`, `delete_file`; `iris/tools/files.py`) and `write_todos` only with a `workspace`, and
  `on_file` is told of each `FileChange` as it is done. `plan.md` is written by `write_todos` alone
  (`iris/planning/todos.py`, which imports nothing of `iris.tools`). The commands list on standard error what was done
  to each file (`file_lines`, `print_files` in `iris/effects.py`; `LiveConversation.files()`).
- Documents: only `iris/rag/index.py` imports Chroma, lazily and with its telemetry off; only
  `iris/rag/citations.py` says that a Citation holds. Reading an
  index never writes on the disk, and a rebuild goes aside until `commit`. The model finds a passage of the documents with
  `search_docs`, offered when something is indexed, and opens a file with `read_document`, indexed or not; no other Tool reaches them. Tests, demos and simulated cases use `WordEmbeddings` (`iris/rag/scripted.py`).
  The course's example documents are never copied here.
- PDFs (ADR-0017): only `iris/harness/pdf.py` imports `pdfplumber`; `iris/harness/pdf_tables.py` rebuilds the
  ruled tables from the page objects it hands over.
- Created documents (ADR-0019): only `iris/harness/typeset.py` imports the libraries that read Markdown and write
  PDF and DOCX, when first used; nothing the text names is opened.
- Fixed course contracts, never rename or change signatures: `LLMProvider.complete(messages,
  tools=None) -> LLMResponse` (`iris/harness/gateway.py`); `LLMResponse`, `ToolCall`, `Usage`
  (`iris/schemas/llm.py`); `load_system_prompt(identity_path: str) -> str`
  (`iris/harness/prompt_loader.py`); `Profile(name, identity_path, enabled_skills, enabled_tools)`, `load_profile(name)`
  (`iris/config/profiles.py`); `iris/llm_hello.py`; `SOUL.md`; `Note`, `Reminder`,
  `Contact`, `AgentResponse` (`iris/schemas/domain.py`), `parse`, `parse_with_retry`,
  `OutputValidationError` (`iris/harness/output_parser.py`), `Store`
  (`iris/mock_backend/store.py`) and the seed (`iris/mock_backend/seed.py`); `ToolCall(id, name,
  arguments)` in the messages of a Turn (`iris/schemas/llm.py`); `ToolSpec(name, description,
  parameters, risk)`, `ToolResult(call_id, content, error)`, and our last field `approved` (ADR-0024), `RiskLevel.READ_ONLY | SIDE_EFFECT |
  CRITICAL` (`iris/schemas/tools.py`); `ToolRegistry.register(spec, fn)`, `.specs()`,
  `.execute(call)` (`iris/tools/registry.py`); `ApprovalGate.requires_approval(call)`,
  `.request(call)` (`iris/gates/approval.py`); `AgentLoop.run(user_message) -> AgentRun`
  (`iris/harness/loop.py`); `build_agent(tools, system_prompt, checkpointer)`, `Agent.invoke(messages) -> AgentRun`
  (`iris/harness/agent.py`), `build_deep_agent(skills, tools, identity, mcp) -> Agent` (`iris/harness/deep_agent.py`: with `skills` it names them after the
  identity and adds `load_skill` to `tools`; `mcp` is still refused); `TurnController.should_continue` (`iris/harness/turn_controller.py`);
  `StopReason`, `Turn`, `AgentRun` (`iris/schemas/run.py`); `ContextManager.build(run, extra=None)
  -> list[Message]`, `.compact(messages) -> list[Message]`, `.should_compact(messages) -> bool`,
  `.restart(goal, run) -> list[Message]` (`iris/harness/context_manager.py`); `ContextArchive.save(content, kind) -> str`
  and `.read(ref, offset=0, limit=200) -> str` (`iris/harness/context_archive.py`); `Message`
  (`role, content, tool_call_id, pinned, tool_calls`), `ContextPolicy` (`max_tokens,
  compact_threshold, always_include, keep_recent, max_tool_result_tokens`) and
  `ContextBudgetExceeded`, `Handoff(goal, done, pending, artifacts, archive_ref)`
  (`iris/schemas/context.py`); `MemoryEntry`, `UserProfile` (`iris/schemas/memory.py`);
  `MemoryStore.for_user(user_id)`, `.remember(entry) -> str`, `.recall(query, k=5)`,
  `.get_profile(user_id)`, `.update_profile(user_id, patch)` (`iris/harness/memory.py`);
  `SessionState` (`iris/schemas/memory.py`), `StateManager.for_user(user_id)`, `.load(session_id)`,
  `.save(state)` (`iris/harness/state_manager.py`);
  `RunBudget.charge(usage, model)`, `.snapshot()`, `BudgetSnapshot(tokens_used, cost_used, exhausted)`,
  `BudgetExhausted` (`iris/harness/budget.py`); `Telemetry.record(run)`, `.summary(window)`
  (`iris/runtime/telemetry.py`);
  `EvalCase`, `EvalResult`, `SuiteReport` (`iris/schemas/eval.py`), `Evaluator.evaluate(case, run)`,
  `EvalSuite.run(cases)` (`iris/runtime/verification.py`); `GOAL_COMPLETE`, `Goal`, `Outcome`, `Verification`,
  `CriterionVerdict`, `RubricResult` (`iris/verification/goal.py`), `Verifier.verify(goal, run)`,
  `RubricJudge.grade(goal, run)` (`iris/verification/verifier.py`);
  `ingest(paths) -> IngestReport`, `chunk(text, policy) -> list[Chunk]` (`iris/rag/ingest.py`),
  `Retriever.search(query, k=5, after=None)`, `EmbeddingMismatch` (`iris/rag/retriever.py`),
  `Embeddings.embed_documents`, `.embed_query`, `embedding_name`, `embeddings_from_config` (`iris/rag/embeddings.py`),
  `Chunk`, `ChunkPolicy`, `Citation`, `IngestReport` (`iris/schemas/knowledge.py`);
  `CellRef(source_ref, row, column, value)`, `citation_supports(citation, cell) -> bool` (`iris/rag/support.py`);
  `MediaRef(path, mime_type, pages)`, `ExtractMode`, `ExtractResult(content, source_ref, mode_used, cost_hint)`, `ContentPart(kind, payload)`
  (`iris/schemas/media.py`), `build_content(text, media)`, `extract(ref, mode)` (`iris/harness/multimodal.py`);
  `SqliteStore(db, user_id)` with the operations of `Store` (`iris/mock_backend/sqlite_store.py`);
  `Workspace.for_user(user_id)`, `.resolve(path)`, `.read_only()`, `OutsideWorkspace`
  (`iris/workspace/workspace.py`); `crea_documento(markdown: str, formato: "pdf" | "docx", nome: str) -> str`, the
  relative path (`iris/tools/documents.py`), whose Italian names and the folder `lavoro` are the course's.
- Contents that are not only text: `Message.content` is a string or a list of `ContentPart`; whoever reads it outside
  the Providers uses `text_of` (`iris/schemas/media.py`). A message holds the name of an image, never its bytes, which
  `as_provider_dict` loads when a request leaves, by the `images` it is given (`Files.image` in the commands).
- Reading (ADR-0017, `docs/reading.md`): only `iris/harness/pdf.py` imports the PDF libraries, behind one lock, and only
  `iris/harness/images.py` imports Pillow. `choose` sends nothing, `extract` asks the model a page at a time; the
  thresholds are proven on `tests/fixtures/media`, drawn by `python -m tests.draw_fixtures`, never copied from the course;
  those of the ruled tables on documents drawn in `tests/test_pdf_tables.py` and `tests/test_multimodal.py`.
- A path that comes from the model or from the page becomes a file only through `Files` (`iris/files.py`, ADR-0018) or,
  for what IRIS produces, `Workspace` (`iris/workspace/workspace.py`), each of one Owner, whom the program names.
  The page gives a file of the `Workspace` only as a download (`GET /api/files/`), one answer for every path that is not one.
  A file there is replaced or deleted only as `look` saw it (`replace`/`delete`, else `Changed`); nothing is written,
  changed or deleted through a link or under a hidden name, and every write is whole.
  The bytes of its mark `.iris` are a lasting format: changed, the Workspaces already there are no longer known. Only
  `in_a_workspace` decides what is in a Workspace, and so is never a source.
- The real web search (ADR-0016): `iris/real/web_search.py` declares the Tool and charges the budget (`RunBudget.spend`), a
  `WebSearch` (`iris/providers/openai_web_search.py`, the only one that knows the service) searches, `iris/real/pages.py` tells
  the page and the terminal which addresses were found. An address becomes a link only through `web_address`.
- A Memory is embedded in `MemoryStore` only, before the transaction; `EmbeddingError` there means by words, never a lost Memory.
- Our own names, not fixed by the course but relied on by later steps: `Schema`
  (`iris/schemas/domain.py`), `VALID` (`tests/examples.py`) and `NotFoundError`
  (`iris/mock_backend/store.py`); `ToolRegistry.check`, `.effect`, `.grant`, `.risk`
  (`iris/tools/registry.py`), `Effect`, `Shown` (`iris/schemas/effect.py`), `ApprovalGate.ask_about`
  and `description` (`iris/gates/approval.py`), `run_turn`, `TurnResult`, `handle_calls`, `Outcome` (with `.message`,
  `.line`, `.status`) and `offered` (`iris/harness/tool_turn.py`); `TurnController.check`,
  `.check_budget` and its `clock` (`iris/harness/turn_controller.py`); `run_as_dict`
  (`iris/schemas/run.py`); `ContextManager.offer`, `.start`, `.keep` and `.measures`, the compaction helpers
  (`iris/harness/compaction.py`), the printing of a Run and its context for the commands
  (`iris/run_output.py`),
  `ContextArchive.size`, `estimate` (`iris/harness/tokens.py`) and `as_provider_dict`
  (`iris/schemas/context.py`); the scripted model and clock for tests and demos
  (`iris/harness/scripted.py`); `LiveConversation` with `.decide`, the refusals `Busy`, `Closed`
  `NotOpen` and `NotSaved`, `ConversationState.pending`, `Exchange.asked` and `.current`, `Asked` and `Answer`
  (`iris/live_conversation.py`, `iris/exchange.py`), on which any channel that approves a Pending call builds;
  `find_recipient` (`iris/tools/send_message.py`); `page` and its `pending` key
  (`iris/web/view.py`); `Telemetry.latest`, `.trace` and `Accounts`, on which the checks of the next step build;
  `contains`, `Checked.extract`, `Checked.headings` and `without_sources` (`iris/rag/citations.py`), `missing` (`iris/rag/support.py`),
  `Table` and `tables` (`iris/rag/tables.py`), the only place that says what a table is; the strategy `table` of
  `ChunkPolicy` and `CHUNKING` (`iris/rag/ingest.py`), the one chunking of every indexing, read when `ingest` is called:
  `table` 1200/100, chosen in `docs/chunking.md` and changed only by another measure;
  `reading_keys` (`iris/harness/multimodal.py`), and `Question`, `read_questions`, `right`, `Answered`, `judged` and `Numbers` (`iris/rag/cell_answers.py`), which say what counts
  in a comparison of chunkings. Its corpus, `evals/chunking/`, is drawn by `python -m tests.draw_chunking` and is no case of the suite.
- What is kept (ADR-0010): only `iris/harness/database.py` opens the file, and every statement runs in
  its `transaction()`, or `reading()` when it only reads; every table has `user_id`, and a query filters by it before ordering and
  limiting. Only the commands open the kept file, with `open_kept` (`iris/kept.py`); demos and tests
  use `Database()` or a temporary one: `tests/conftest.py` points `IRIS_DB` away from the real file.
- Whoever asks the model for a Run charges its `RunBudget`: the loop its own requests, `Meter` those of the
  summaries. A budget used up never opens again, so each Run gets a new one: from `Accounts`
  (`iris/accounts.py`), which also records the Run, or from `new_budget` in the suite and in the comparison of
  chunkings (`iris/rag/compare_chunking.py`), whose Runs are not those of the Owner; with a simulated model both
  use a plain `RunBudget()`. The judge of a Run spends that of the Run. Prices are never written in the code.
- An answer is shown only through `without_marker`; `final_message` keeps the marker,
  and so does a Trace, which is the record. `Verifier` judges and
  nothing else, and `RubricJudge` is the only judge. `EvalSuite` knows only a function from a case to its
  Run. Never change IRIS just to make a case pass, nor repeat a live case until it does.
- A saved Conversation is written whole with `StateManager.write` (ADR-0011): by the page after each
  finished Run, by the chat with `/save`. What the person was asked is in its record as `Asked.shown`, and
  the fields `name`, `channel`, `address` and `text` of an earlier record are still read
  (`iris/exchange.py`). Its messages come only from `ContextManager.conversation()`, and go back only
  through `resume()`, with the Runs of its record. `write` is given when the Checkpoint it replaces was
  saved and refuses with `Changed` when another program saved meanwhile. `save` is the course contract,
  for other callers.
- The Profile and the Memories are text written by the model from what the person said: they enter a
  request as data, never as a system message.
- Text rules, kept in one place each: invisible characters are refused and a text with no visible
  character is blank, and what no eye can tell in the name of a file is written by its code (`spelled_out`, and
  `quoted` of `iris/harness/problems.py` for a name) (`iris/schemas/text.py`); a duplicate key in tool arguments is an error, and an
  error text has at most 10 problems of 200 characters, never repeating the received value
  (`iris/harness/problems.py`); a Turn handles at most 8 calls (`MAX_CALLS`,
  `iris/harness/tool_turn.py`).
- Only the `ContextManager` builds the Context of a Run: the loop and the commands never assemble
  the messages of a request themselves.
- Only `handle_calls` (`iris/harness/tool_turn.py`) calls `execute` on the registry it is given;
  `run_turn` and `iris/harness/agent.py` reach tools only through it. The order of its checks keeps a critical
  call from running without approval. The registry it is given may be a wrapper that passes the call
  on, as `_Watched` (`iris/live_conversation.py`) does to record each outcome at once. A Tool is a
  function, or an object with `resolve(**arguments) -> Effect`, which changes nothing: the registry
  resolves a call once, and that effect is checked, shown, approved and run. A critical Tool must
  have `resolve` and its effect must show something (`Shown`); `Effect.run`, what happens without a
  yes, never destroys a file. The terminal and the page say `Shown` in their own words.
- Callers (`iris/llm_hello.py`, `iris/structured_hello.py`, `iris/tools_hello.py`,
  `iris/agent_hello.py`, `iris/chat.py`, `iris/web/__main__.py`, `iris/demo_ciclo.py`, `iris/demo_file.py`) never name a vendor; vendor code and translation stay in
  `iris/providers/`.
- No credential in any versioned file; `.env` is git-ignored.
