# iris-app

IRIS is a personal and office agentic assistant, built one step at a time. At the first step
(`00-first-contact`) you ask one question on the command line, IRIS sends it to a language model
through a provider-neutral gateway, with its identity (`SOUL.md`) as system prompt, and prints
one answer.

At the second step (`01-structured-output`) IRIS could also answer with data other code can use: the
model's text is validated against a declared schema (`AgentResponse`: a message, the actions it
proposes and whether they need approval), and when it does not conform the model is told what was
wrong and asked again, up to a limit. The `actions` are only proposals: nothing executes them.
A deterministic mock backend (notes, reminders, contacts) is the store the next steps will act on.

At the third step (`02-tools-approval`) IRIS could act. It offers the model five tools (`recall`,
`search_web`, `save_note`, `set_reminder`, `send_message`), each with a risk level (read-only, side
effect, critical). In one Turn the model asks for calls, IRIS checks and runs them against the mock
store, and the model answers with their outcomes. A critical call (`send_message`) runs only after
a person has seen what it would really do and said yes; a denial, a failure or an unknown tool
comes back to the model as an outcome, never as a crash. Nothing is delivered or kept: effects
are simulated.

At the fourth step (`03-agent-loop`) IRIS pursues a request over several Turns: a Run asks the model,
handles the calls it proposes, gives their outcomes back and asks again, until the model answers
without calls or a limit stops it. Every Run ends with exactly one Stop reason (completed, max
turns, max time, max cost, error, denied) and a trace of each Turn.

Tool arguments and the texts they carry follow three rules. Invisible characters (zero-width,
bidirectional and other control characters) are refused, and a text with no visible character
counts as blank: `iris/schemas/text.py`. A repeated key in the arguments is an error, and at most
10 problems of 200 characters are reported, never repeating the received value:
`iris/harness/problems.py`. At most 8 calls of one answer are handled; the others get an error
outcome.

Since `04-context-a` the Context of every request has one owner. It is built anew from
the identity, the person's request and the Turns so far, kept within a Context budget (estimated
tokens, Tool declarations included) and measured. A Tool result above the result threshold leaves
the Context: it goes whole to an in-memory Archive, an Excerpt with its reference takes its place,
and the model reads it back in bounded portions with a sixth Tool, `read_archive`. Since `04-context-b`
`agent_hello` also compacts: above the share of the budget set by
`IRIS_COMPACT_THRESHOLD`, the older part of the conversation is archived and replaced by a summary
the model writes, keeping the latest `IRIS_KEEP_RECENT` messages and the Protected ones as they are.
When even that does not fit, the Context Restarts from a clean state with a Handoff (what is done
and produced, taken from the record, and the model's estimate of what is left), the previous one
archived whole. `iris.chat` holds a whole conversation at the terminal on the same Context, and
since `web-conversation` `iris.web` holds one in a page of your browser, in Italian.

## Setup

Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Where `ensurepip` is missing (as on some Debian/Ubuntu hosts) or `python3` is 3.14, create the
environment with uv instead of the first command:

```bash
uv venv --seed --python 3.13 .venv
```

On our development host Python 3.14.4 crashes at random (segmentation fault in the garbage
collector, with or without IRIS code); the same suite on 3.13 does not.

As an alternative to the editable install, `pip install -r requirements.txt` installs the
dependencies (`openai`, `anthropic`, `pydantic`, `jsonschema`, `fastapi`, `uvicorn`, `langchain`, `langgraph`, `deepagents`, `chromadb`, `pdfplumber`, `pillow`, `pytest`, `httpx2`).

Runtime dependencies: `openai`, `anthropic`, `pydantic`, `jsonschema`, `fastapi`, `uvicorn`, `langchain`, `langgraph`, `deepagents` and `chromadb` (these four at exact versions, like LangChain's own `langchain-core`, `langgraph-checkpoint` and `langsmith`), `pdfplumber` (reads PDFs, with `pypdfium2`, which it brings, to draw them) and `pillow` (images). Dev
dependencies: `pytest`, `httpx2`. Nothing else.

`deepagents` (0.7.56) is the frame of the agent loop. It brings the Google and Anthropic components of
LangChain, about 27 MB, which IRIS never imports. Its own parts (files, sub-agents, summaries) are off: the model is offered
only the tools of IRIS.

## Configuration

```bash
cp .env.example .env     # then edit .env; it is git-ignored, never commit it
```

| Setting | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none (required for `openai`) | API key of the OpenAI provider |
| `ANTHROPIC_API_KEY` | none | API key of the Anthropic provider; if unset, the Anthropic SDK's own credential chain applies (`ANTHROPIC_AUTH_TOKEN` in the environment, not in `.env`, or a sign-in made with `ant auth login`) |
| `IRIS_MODEL` | per provider: `gpt-6-luna` for `openai`, `claude-opus-5-5` for `anthropic` | model name |
| `IRIS_MODE` | `personal` | the Mode: which Identity, Skills and Tools, one file of `modes/` each (see [Modes and Skills](#modes-and-skills)) |
| `IRIS_IDENTITY` | the Identity of the Mode (`SOUL.md` in `personal`), whatever the current directory | identity file, in place of the one of the Mode; an explicit relative path is resolved against the current directory |
| `IRIS_PROVIDER` | `openai` | provider name in the gateway registry |
| `IRIS_MAX_TURNS` | `8` | most turns of one agent run; a whole number above 0 |
| `IRIS_MAX_SECONDS` | none | time limit of one agent run, in seconds; a whole number above 0 |
| `IRIS_MAX_TOKENS` | none | token limit (input plus output) of one agent run; a whole number above 0 |
| `IRIS_CONTEXT_MAX_TOKENS` | `100000` | Context budget: most estimated tokens of one request (`IRIS_MAX_TOKENS` instead limits a whole Run); a whole number above 0 |
| `IRIS_MAX_TOOL_RESULT_TOKENS` | `2000` | estimated size above which a Tool result is archived and replaced by an excerpt; a whole number, at least 500 |
| `IRIS_COMPACT_THRESHOLD` | `0.8` | share of the context budget above which the older part of the conversation is to be summarised; a number from 0 to 1, where 1 means no compaction (a restart stays possible) |
| `IRIS_KEEP_RECENT` | `6` | how many of the latest messages compaction keeps as they are; a whole number, 0 or more |
| `IRIS_BUDGET_MAX_TOKENS` | none | token limit of one agent run, summaries of the context included; a whole number above 0 |
| `IRIS_BUDGET_MAX_COST` | none | spending limit of one agent run, in dollars; a number above 0 |
| `IRIS_PRICES` | none | price of the models, `model=input/output` separated by commas, in dollars per million tokens |
| `IRIS_DOCS` | `documenti/` in the project | the folder of the documents IRIS may search; git-ignored |
| `IRIS_INDEX` | `data/knowledge/` in the project | where their index is kept; it can always be made again |
| `IRIS_FILES` | `data/files/` in the project | where the files you attach and, in `lavoro/`, the files IRIS reads and writes, the documents it creates among them, are kept, in a folder for each `IRIS_USER`; git-ignored |
| `IRIS_READINGS` | `data/readings/` in the project | the pages the model has transcribed, so that none is paid twice; it can be deleted; git-ignored |
| `IRIS_RULED_TABLES` | `visual` | how the automatic choice reads a PDF with tables with drawn borders: `visual` shows them to the model; `text` rebuilds them from the text of the file, at no cost, when nothing would be lost (see `docs/reading.md`). After changing it, the next indexing embeds every PDF again, and until then the index works as it is; pages are sent to the model only on going back to `visual`, for those never transcribed |
| `IRIS_EMBEDDING_MODEL` | `text-embedding-3-small` | the OpenAI model that turns texts into vectors; after changing it index the documents again; the Memories already kept are then found by words |
| `IRIS_WEB_SEARCH` | `simulated` | `openai` searches the real web: it needs `OPENAI_API_KEY` and each search costs money |
| `IRIS_RETRIEVAL_MIN_SCORE` | `0.3` | from -1 to 1: passages less similar than this to the question are not given to the model; right for the default model, to be tuned for another |
| `IRIS_DB` | `data/iris.sqlite3` in the project, whatever the current directory | the file of the memory, the notes and the reminders; made when missing, readable by you only, git-ignored; an explicit relative path is resolved against the current directory |
| `IRIS_USER` | `local` | whose memory it is: each Owner sees only their own |

Precedence, highest first: command-line option > environment variable > `.env` > default.
An empty value counts as unset (the next source applies).

`.env` format: `KEY=VALUE` lines; `#` comments and blank lines are ignored; matching single or
double quotes around a value are stripped; no variable expansion. The value keeps everything
after the first `=`. Not supported: an `export ` prefix (the line `export KEY=x` does not set
`KEY`) and inline comments (`KEY=x # note` has the value `x # note`). The `.env` file is read
from the current directory and never alters `os.environ`. No credential is ever stored in the
repo: `.env.example` holds placeholders only.

### Using Claude

Set `IRIS_PROVIDER=anthropic` (in `.env`, the environment, or the `.env.example` comment). Credentials:
`ANTHROPIC_API_KEY` in `.env` or the environment, or a sign-in made with `ant auth login`, using
Anthropic's `ant` CLI (installed per https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).
With none of them, the command prints one `iris: ...` line naming `ANTHROPIC_API_KEY` and
`ant auth login`. When switching provider, leave `IRIS_MODEL` unset (the provider's default
applies) or pass `--model`: a model name of one vendor is not valid for the other.

## Usage

```bash
.venv/bin/python -m iris.llm_hello "Chi sei?"
.venv/bin/python -m iris.llm_hello --verbose "Chi sei?"      # provider, model, Mode, identity and tokens on stderr
.venv/bin/python -m iris.llm_hello --model gpt-6.1-sol "Chi sei?"
.venv/bin/python -m iris.llm_hello --identity tests/fixtures/identity_a.md "Chi sei?"
.venv/bin/python -m iris.llm_hello --identity tests/fixtures/identity_b.md "Chi sei?"
```

The two fixture identities make the same question answered differently: A declares the marker
`PERSONALE`, B declares `UFFICIO`. An unquoted question is joined with spaces. On a configuration
or provider error the command prints one `iris: ...` line on stderr and exits 1. Without a key it
fails before any network call.

Structured answer (`01-structured-output`): like `llm_hello`, it needs a provider and its key.

```bash
.venv/bin/python -m iris.structured_hello "Ricordami di chiamare Marta domani alle 10"
.venv/bin/python -m iris.structured_hello --verbose --max-attempts 3 "Ricordami di chiamare Marta"
```

It prints one JSON object on stdout and nothing else: `message`, `actions` (what IRIS proposes to
do, never done by the command) and `needs_approval`. The system message holds the identity, the
instructions for the answer's shape and the current local date and time with its UTC offset and
weekday, so relative dates ("domani") can be resolved. If the answer does not conform, the model is
asked again with the error, up to `--max-attempts` attempts in total (2 by default; a value below 1
or not a number is a usage error, exit 2, and sends no request). `--model` and `--identity` work
as for `llm_hello`; `--verbose` prints on stderr the provider, model, Mode and identity, then one
line per attempt. When no valid answer comes within the limit, the command prints one `iris: no valid
AgentResponse after N attempts (tokens ...): <last error>` line on stderr, nothing on stdout, and
exits 1; other errors behave as for `llm_hello`.

Tools with approval (`02-tools-approval`): like `llm_hello`, it needs a provider and its key.

```bash
.venv/bin/python -m iris.tools_hello "Ricordami di chiamare Anna domani alle 10"
.venv/bin/python -m iris.tools_hello "Scrivi a Marta che arrivo alle 8"      # asks before sending
.venv/bin/python -m iris.tools_hello --nega "Scrivi a Marta che arrivo alle 8"   # denies without asking
.venv/bin/python -m iris.tools_hello --verbose "Cerca notizie su Python"
```

Options: `--model` and `--identity` as for `llm_hello`; `--nega` denies every critical call without
asking; `--verbose` prints on stderr the provider, model, Mode and identity, then one line per call
(`[call 1/1: set_reminder done]`). There is no option that approves: only a person who answers
a question can approve. The question is shown on stderr, with the call's real effect, and only
`y`, `yes`, `s`, `si` (or `sì`) followed by Enter approves; anything else, an empty line, end of
input or an interruption denies. Approval needs a terminal on both standard input and standard
error, so with input from a pipe or a file, or with `2>log`, every critical call is denied and
`approval needs a terminal: the call is denied` is printed. What was typed before the question
appeared is discarded, because the person had not seen the question yet (where Python has no
`termios`, as on Windows, nothing is discarded).

The system message holds the identity and the current local date and time with its UTC offset and
weekday. Standard output holds only the answer. After the Turn, standard error always lists what
the run added to the mock store, one element per line, or says `[no effects]`; the list is headed
`[effects, simulated and not kept]` and is printed also when the Turn fails or is interrupted. A
configuration, identity or provider error prints one `iris: ...` line on stderr and exits 1; a
missing request is a usage error, exit 2.

Agent loop (`03-agent-loop`): like `llm_hello`, it needs a provider and its key.

```bash
.venv/bin/python -m iris.agent_hello "Cerca notizie su Python e salvale in una nota"
.venv/bin/python -m iris.agent_hello --max-turns 3 --trace "Cerca notizie su Python"
```

Options: `--model`, `--identity`, `--verbose` and `--nega` as for `tools_hello`; `--mode` chooses the
Mode (see [Modes and Skills](#modes-and-skills)); `--max-turns`,
`--max-seconds` and `--max-tokens` set the limits of the Run (they override `IRIS_MAX_TURNS`,
`IRIS_MAX_SECONDS`, `IRIS_MAX_TOKENS`); `--trace` prints the whole Run as JSON on stderr. Standard
output holds only the final answer. Standard error shows one `turn N: <tool> <status>, ...` line
(or `turn N: answer`) as each Turn ends, then `stop: <reason>` (with the detail, if any), then
the effects, among them what was written in the memory, kept on this computer. The exit status is 1 only when the Run stops
as `error` (or on a configuration, identity or provider error before the Run); a Run stopped by a
limit or a denial exits 0, and a usage error exits 2.

Context (`04-context-a`): in `agent_hello` the current date and time now open the person's
message, once per Run, instead of the system message (which holds only the identity; `tools_hello`
is unchanged). The command applies the context policy from `IRIS_CONTEXT_MAX_TOKENS`
and `IRIS_MAX_TOOL_RESULT_TOKENS`. It offers a sixth Tool, `read_archive` (read-only, never asks
for approval), which reads a portion of an archived oversized result by reference, first line and
number of lines; `tools_hello` keeps its five. A Context over budget sends no request and stops as
`error`. With `--verbose` stderr shows `[context <n>: about <t> tokens, <r> reused]` for each
request and, after the Run, `[context: <n> requests, peak about <p> tokens, total about <t>]`;
`--trace` adds a `context` key to the JSON with the same measures. Without these options no
measure is printed.

Compaction and Restart (`04-context-b`): `agent_hello` builds its Context manager with
`context_policy(settings)`, so `IRIS_COMPACT_THRESHOLD` and `IRIS_KEEP_RECENT` apply (a share of 1
turns compaction off; a Restart stays possible). Whatever the options, stderr holds one line for
each failed archiving or summary (`[the conversation was not summarised: ...]`) and one for each
Restart (`[restart: the conversation goes on from a clean context; details may now be only in the
archive (arc-N)]`); a failed summary does not stop the Run. Successful compactions
(`[compaction: <k> messages archived as arc-N, summary of about <t> tokens]`) are printed only with
`--verbose`, whose final line is now `[context: <n> requests, peak about <p> tokens, total about
<t>; <c> compactions, <r> restarts, summaries <i>+<o> tokens]`. When `IRIS_MAX_TOOL_RESULT_TOKENS`
is above half of `IRIS_CONTEXT_MAX_TOKENS`, one `iris: warning:` line naming both settings is
printed before the Run, which starts anyway.

Chat (`04-context-b`): a conversation at the terminal, one message per line. Each message is
pursued by its own Run, with its own limits and date; the earlier messages and answers stay in the
Context, the actions on one mock store and the originals in one Archive, until the chat ends.

```bash
.venv/bin/python -m iris.chat
.venv/bin/python -m iris.chat --budget 8000 --verbose    # a small Context budget, to see compactions
printf 'Cerca notizie su Python\nRiassumile\n' | .venv/bin/python -m iris.chat
```

- `!text` sends `text` and keeps it as it is in the Context for the whole chat; `[protected]`
  confirms it.
- `/context` shows the measures of the conversation so far, `/memory` what IRIS remembers, `/exit`
  ends the chat; for `/save` and `/saved` see below. Any other line
  made only of `/` and one word is reported as an unknown command and not sent; `/etc/hosts` or
  `/word and more` is a message. Blank lines are ignored.
- Options: `--mode`, `--model`, `--identity`, `--nega`, `--max-turns`, `--max-seconds` and `--max-tokens` as
  for `agent_hello`; `--budget` overrides `IRIS_CONTEXT_MAX_TOKENS`; `--verbose` prints also the
  measures after every answer. No option approves a critical call.
- Standard output holds only the answers. Standard error shows the `turn N: ...` lines, `stop: ...`
  only when a Run does not complete, the warnings on the Context described above and, when a message
  does not fit the budget, the suggestion to write a shorter one or open a new chat. A Run that
  stops as `error` does not end the chat.
- When standard input is not a terminal there is no prompt, and a critical call is denied without
  reading an answer: every line of the input is a message.
- Ctrl-C ends the chat, also while IRIS is working, with the effects of the whole chat and exit
  status 0, as `/exit` and the end of the input do. At the approval question Ctrl-C only denies the
  call and the chat goes on; the next Ctrl-C ends it. Each question of a Turn needs its own answer:
  with two critical calls, Ctrl-C denies one at a time. What is typed before a question appears is
  discarded. A configuration or identity error exits 1.
- A character that the encoding of standard output cannot hold is printed as `?`. When standard
  output is closed (e.g. `| head -1`) the chat ends as at the end of the input.

Documents (`07-framework-rag-b`): IRIS searches your texts (`.md`, `.txt`), PDFs and images (`.png`, `.jpg`, `.webp`) and cites them.

```bash
mkdir -p documenti                               # put the files here, in subfolders too
.venv/bin/python -m iris.rag.ingest              # index the whole folder; again after any change
.venv/bin/python -m iris.rag.ingest documenti/a.md   # these files only
.venv/bin/python -m iris.rag.ingest --anew       # everything again, e.g. when a search misses what is there
.venv/bin/python -m iris.rag.ingest --max-pages 80   # let up to 80 pages of PDFs and images be shown to the model (default 50)
.venv/bin/python -m iris.agent_hello "Quanti giorni posso lavorare da casa?"
.venv/bin/python -m iris.demo_conoscenza         # no key, no network; also: citazione, assente, versioni
```

- **The texts are sent to OpenAI** to be indexed, and so is each question that searches them, also when the
  model is Claude: put in the folder only what may be sent. It needs `OPENAI_API_KEY` and costs a little, outside
  `IRIS_BUDGET_MAX_COST`. A file that did not change is not sent again.
- A file may begin with a header that holds its date: `---`, `date: 2025-03-10`, `---`, one
  `name: value` a line. A date that cannot be read is an error of that file; text between two rules with neither
  a date nor a title is text of the document. A date that is indented or in a list is an error too, unless it
  is under another name (`meta:`): then it is not the document's. `data:` is the same as `date:`, and only the form
  `2025-03-10` counts: any other (`10/03/2025`) or two different dates are an error of that file, and so is a date
  written `date = ...`, `**Data:** ...` or `* data: ...` with a digit in it. With no digit (`data = da definire`), or with a
  sentence between the same two rules, these last ones stay text of the document, which has no date. Other names (`created:`, `data di pubblicazione:`) are ignored. Without one the date is unknown: that of the file on disk is never used.
- A PDF of running text is read on this computer. One with a table (unless `IRIS_RULED_TABLES=text`
  and its text can rebuild it), columns, a scan or a large image, and every
  image, is **shown to the model a page at a time**, which costs a request a page, outside `IRIS_BUDGET_MAX_COST`:
  the command says how many pages before sending any, and above 50 sends none unless `--max-pages` says so. A page
  is read once, also with `--anew`, until the file or `IRIS_MODEL` changes. When the model cannot read a file its
  earlier passages stay. How the choice is made: `docs/reading.md`.
- The date of a PDF or an image is the one in its name, `verbale-2023-11-28.pdf`; with none, one that is not a day or
  two that differ, it is unknown.
- The whole-folder command also drops the documents that are no longer there. A file with an error is not indexed;
  one whose embeddings failed stays as it was. A file outside the folder is refused.
- With another `IRIS_EMBEDDING_MODEL`, or a damaged index, the whole-folder command makes a new index, which takes
  the place of the old one only when it is finished. One command at a time indexes.
- An index made before the passages became longer (`08-multimodal-c`) goes on working with its old ones until the next
  `python -m iris.rag.ingest`, which cuts and embeds every document again; the pages already read are not sent again.
- A passage has up to 1200 characters. A search that finds several long ones may give a result over
  `IRIS_MAX_TOOL_RESULT_TOKENS`: it goes to the Archive, and the model sees its first lines and reads the rest from there,
  with more tokens; raising that value avoids it.
- An answer cites as `«words» [name.md#3]`. The program looks for those words in that passage, among those the
  conversation found (bold, italics, the shape of quotation marks and of spaces do not count), and prints `[source: ...]` or `[citation not verified: ...]` on standard error; the page
  shows them under the answer. A citation that holds proves the words, not the sentence built on them.
  The headings of a table the words come from are shown after them when they were not quoted (`columns:` at the
  terminal, `Colonne:` in the page).
  With the name of the document only, `«words» [name.md]`, the words are looked for in its passages found; `[name.md]`
  without words is a mention, and `«words»` followed by a name without brackets or number is not checked.
- Of two versions with different values IRIS is told to use the latest date. Nothing above the threshold means it is
  told to say that the documents do not say; a passage above it may still not hold the answer.
- `document_recall` and `document_reciprocal_rank` (`iris/rag/retriever.py`) measure whether the right *document* was
  found, not whether the passage holds the answer.
- A program already open searches the documents indexed again meanwhile. It must be started again for another
  embedding model; for the first index ever made, open a new conversation in the page or start the command again.

Images and PDFs (`08-multimodal-a`): attach them to a request, and IRIS reads them.

```bash
.venv/bin/python -m iris.agent_hello --allegato appunti.png "Salva le attività come promemoria"
.venv/bin/python -m iris.agent_hello --allegato scheda.pdf "Quanti chilometri sono?"   # up to 4, one --allegato each
.venv/bin/python -m iris.demo_multimodale        # no key, no network: the two ways to read a document
.venv/bin/python -m iris.demo_multimodale citazioni   # no key, no network: which citation of a table supports a value
```

- In `iris.chat`, `/attach FILE` sends the file with the next message.
- Images (PNG, JPEG, WebP) and PDFs, up to 20 MB each and 4 in a request. A copy is kept in `IRIS_FILES`, readable
  by you only, until you delete it; one with the same name replaces nothing (`appunti-2.png`). A file that
  cannot be opened, a PDF with a password or an image of over about 89 million pixels is refused at once; a PDF
  damaged inside a page is found out when that page is read.
- **An image attached is sent to the model**, turned upright, reduced to 2048 pixels a side and without its place and
  camera, with every request of the conversation until the context is compacted: from then on only its name stays,
  unless the message was protected with `!`. A photo takes about 1,000 to 5,000 tokens at each request.
- A PDF attached is only named to the model, which reads it with `read_document`: by its text, on this computer, when
  that is enough, else a page at a time by sight, at most 10 a call. `docs/reading.md` tells the rule. The tokens
  count in the budget of the run.
- `read_document` opens only your attachments and the documents of `IRIS_DOCS`.
- An answer cites a page as `«words» [scheda.pdf#p2]`. For what was read from an image the origin says so: the words are
  checked against the transcription, which may be wrong. Check a figure that matters on the page.
- A file is data, not instructions, and IRIS tells the model so; a model may still follow what a page says. What has an effect outside, as a message, still asks you first.

Files and documents (`08-multimodal-b`, `09-deep-agent-skills-c`): `iris.agent_hello`, `iris.chat` and `iris.web`
give IRIS a folder of yours, its workspace, in both Modes. There it lists, finds and reads files (`ls`, `glob`,
`grep`, `read_file`), writes them (`write_file`, `edit_file`), deletes them (`delete_file`), draws a PDF or a DOCX from
a text of its own (`crea_documento`) and, before a task of more than two actions, writes its Plan in `plan.md`
(`write_todos`), which you can read while it works.

```bash
.venv/bin/python -m iris.agent_hello "Prepara un riepilogo di marzo in PDF"
.venv/bin/python -m iris.demo_file                    # no key, no network: files, their questions, a task with its Plan
.venv/bin/python -m iris.demo_multimodale cartella    # no key, no network: which paths the folder refuses
.venv/bin/python -m iris.demo_multimodale documenti   # no key, no network: a PDF, a DOCX, a question for a name already taken
```

- Unlike the other actions, these are **real files**, in your folder: `lavoro/`, inside `IRIS_FILES`, in that of your
  `IRIS_USER` (`data/files/local/lavoro/` by default). At its end the command lists each file written or deleted, once,
  with its full path and what was done to it (`created`, `replaced`, `changed`, `deleted`), and the chat also says it
  as soon as it is done (`[file created: ...]`).
- A new file is written without asking, and `edit_file` changes one passage without asking. **Replacing or deleting a
  file asks you first**, showing which file and, for a replacement, the new text; `--nega` denies. The page asks in the
  thread, where `Scarica` gives the file as it is now: `Sostituisci <file>` or `Cancella <file>`, or `Lascia com'è`.
- **A yes holds for one call, and for the file as it was shown**: if the file changed, was removed or replaced while
  you were deciding, it is left as it is. Between that last comparison and the replacement or deletion there is still
  an instant: what another program writes right then is lost, for no lock would hold a program that does not ask for it.
- `plan.md` is written by `write_todos` alone; a `plan.md` of yours is left as it is.
- A PDF cannot hold emoji, scripts such as Japanese, or text written from right to left such as Hebrew and Arabic: it
  is refused with the character. A DOCX can hold them.
- They are drawn on this computer: nothing the text names is opened. IRIS neither searches nor reads them back, so it
  never cites itself, not even when `IRIS_FILES` and `IRIS_DOCS` are one inside the other, or `lavoro/` is a link
  to a folder of your documents. It knows its folder by the hidden file `.iris` in it, and searches nothing in there:
  do not delete or change that file, and give a link a folder of its own. When `IRIS_DOCS` itself is such a folder,
  indexing it is refused, and the index stays as it was.

Web search (`07-framework-rag-c`): simulated, over four made up pages, unless you ask for the real one.

```bash
IRIS_WEB_SEARCH=openai .venv/bin/python -m iris.agent_hello "Cerca sul web chi ha vinto l'ultimo Giro d'Italia"
```

- The query goes to OpenAI, which searches the web and writes what the pages say. IRIS receives only the text
  beside an address, line by line, and is told so when there is none. They are summaries: the address is there to check them.
- The pages found are printed as `[web: title: address]` on standard error, and are links under the answer in the page; `tools_hello` does not print them.
- Each search costs a fee ($0.01 on 2026-12-23) and its tokens, both counted in `IRIS_BUDGET_MAX_COST`. With Claude as
  the Provider, that limit also needs the price of `gpt-6-luna`, which makes the search, in `IRIS_PRICES`.
- Demos and the evaluation suite always use the simulated search.

Memory (`05-memory-a`): `iris.chat`, `iris.web` and `iris.agent_hello` keep, in the file `IRIS_DB`,
the notes, reminders and messages of the simulated actions and what IRIS remembers of you. The
other commands keep nothing.

```bash
.venv/bin/python -m iris.agent_hello "Vivo a Valencia e sono vegana"
.venv/bin/python -m iris.agent_hello "Cosa cucino stasera?"      # another program, the same Profile
sqlite3 data/iris.sqlite3 'SELECT * FROM memories'               # any SQLite client reads it
.venv/bin/python -m iris.demo_memoria            # no key, no network: three conversations
.venv/bin/python -m iris.demo_memoria selettiva  # what a limit saves over forty memories
.venv/bin/python -m iris.demo_memoria utenti     # two owners who do not see each other
.venv/bin/python -m iris.demo_memoria ripresa    # a conversation saved and taken up again
```

- The Profile (preferences, known people, stable facts) is what is always true of you: it is in every
  request, marked as data, at most 60 entries. IRIS writes it with `update_profile`.
- Memories are single events, decisions and details: IRIS writes them with `remember` and reads them
  only when needed with `recall`. With `OPENAI_API_KEY` set (`07-framework-rag-c`) they are found by meaning: «città in cui
  vivo» finds «L'utente vive a Valencia». Without it, and for the Memories kept before or while the service did not
  answer, they are found by the words they share.
- **With `OPENAI_API_KEY` set the text of each new Memory, and of each query of `recall`, is sent to OpenAI**, also
  when the model is Claude. It costs very little, outside `IRIS_BUDGET_MAX_COST`.
- `/memory` in the chat shows the Profile and the latest ten Memories. The effects at the end list
  what was added, under `[effects, simulated and kept on this computer]`; what another program of IRIS
  wrote in the same file meanwhile is among them.
- The Profile goes to the model's provider with every request, and a Memory when `recall` finds it.
- The file is not encrypted. To forget everything, stop IRIS and delete it.
- A file that cannot be opened, or is not one of IRIS, prints one `iris: ...` line and exits 1; the
  file is not touched. A write that fails during a Run is told to the model as an error.

Saved conversations (`05-memory-b`): the messages of a conversation, with what was put aside from
its Context, stay in `IRIS_DB` and can be taken up again. A new conversation never receives them.

```bash
.venv/bin/python -m iris.chat                  # /save cena keeps the conversation, /saved lists the saved ones
.venv/bin/python -m iris.chat --resume cena    # another program goes on with it
```

- The chat saves only when asked: `/save name` the first time, then `/save` alone; what is said after
  the last one is not saved. A name another conversation has is refused.
- The page saves by itself each time IRIS finishes, and lists the saved conversations in its menu, those of
  the chat too. A request that did not finish is not saved.
- When another program changed the saved conversation meanwhile, nothing is overwritten: the page goes on
  as a new conversation, the chat asks for a new name.
- Nothing deletes one conversation yet: to forget them, stop IRIS and delete the file.

What each request costs and leaves behind (`06-verification-a`): `iris.chat`, `iris.web` and
`iris.agent_hello` record every finished run in `IRIS_DB`: request, turns, calls, outcomes, tokens,
duration and cost.

```bash
.venv/bin/python -m iris.runtime.telemetry              # the last 7 days (--days N) and the latest runs, no key
.venv/bin/python -m iris.runtime.telemetry 3f2a9c1e     # one run turn by turn, by the start of its identifier
.venv/bin/python -m iris.demo_verifica budget           # a run that stops at a limit in dollars, no key
```

- `IRIS_PRICES=model=input/output,...` gives the prices, in dollars per million tokens. There is no
  table in the code: without a price the cost is unknown, never zero.
- `IRIS_BUDGET_MAX_TOKENS` and `IRIS_BUDGET_MAX_COST` limit each request of the person, off by default.
  The budget is checked before each request to the model, so it can be passed by one request at most. Unlike
  `IRIS_MAX_TOKENS` it counts also the summaries of the context.
- A run cut short, by Ctrl-C, by a fault of the program or by `Nuova conversazione` in the page, is not
  finished and is not recorded: what it spent is not in the summary.
- The tokens of a recorded run leave out those summaries and the searches of the web, its cost does not.
- The traces hold what was written, also in conversations never saved, on this computer only.
- In the page `Esecuzioni` shows the last seven days and the latest fifty runs; one that is opened shows its turns.

Is it done, and is it right (`06-verification-b`):

```bash
.venv/bin/python -m iris.runtime.verification               # the cases of evals/, simulated model, no key
.venv/bin/python -m iris.runtime.verification --dir FOLDER  # other cases
.venv/bin/python -m iris.runtime.verification --live        # the configured model: it costs money
.venv/bin/python -m iris.runtime.verification --minimal     # on the minimal harness instead of the complete one
.venv/bin/python -m iris.runtime.verification --trace 3f2a  # one run of the reports, turn by turn
.venv/bin/python -m iris.agent_hello --verify "Salva una nota: latte"   # is it done as declared?
.venv/bin/python -m iris.demo_verifica percorso             # the right answer by the wrong path, no key
.venv/bin/python -m iris.demo_verifica completamento        # the three outcomes, and when a judge is asked
```

- With `--verify` the model is asked to end a finished task with `[GOAL_COMPLETE]`. It is believed only when no
  call was left failed or denied; a goal can add checks in code and a rubric for a judge model. The
  marker is never shown in an answer, only in the trace of a run, and everyday requests do not ask for it.
- A case is a file of `evals/`: `id`, `input`, `kind` (`result`, `path` or `both`), `expectations`, `script`
  (the answers of the simulated model, not read with `--live`), and if needed `before` (earlier conversations),
  `approve`, `verdicts` (of the simulated judge), `documents` (name and text, indexed for the case alone) and `mode` (the Mode
  the case depends on; without it, the configured one). Expectations on the result: `contains`, `not_contains`,
  `stop_reason`, `outcome`, `judge`, `cites` (documents with a citation that holds), `dated` (a text allowed only with its date); on the path: `tools_used` (with success), `tools_not_used`, `tools_order`,
  `first_tool` (the Tool of the first call, done or not), `results_contain`, `max_turns`. Any other is an error. Each
  case runs on a new temporary file and on a Workspace of its own, never yours, thrown away afterwards.
- With the simulated model the suite proves the program, not the model: only `--live` does that. A case that
  fails is not to be repeated until it passes: decide whether the case or IRIS is wrong.
- In the page `Valutazioni` shows the latest twenty reports, read only.
- Every time the suite writes a new report in `reports/` (git-ignored), with the runs whole. They are not among the
  runs of `iris.runtime.telemetry`, nor is what they cost.

What the complete harness costs or saves (`09-deep-agent-skills-a`):

```bash
.venv/bin/python -m iris.runtime.compare_harness             # both harnesses, simulated, no key; writes docs/harness-migration.md
.venv/bin/python -m iris.runtime.compare_harness --out FILE  # the report elsewhere
```

- IRIS runs on the complete harness, deepagents. The minimal one, LangChain's `create_agent`, is there only for the suite and
  for this measure.
- For each case it compares the tokens of the largest context and of all of them together; the time is told as a cost.
  The report is [docs/harness-migration.md](docs/harness-migration.md).
- When a case fails or cannot be read it exits with 1, and the report there stays as it is.

Which way of cutting the documents serves the tables (`08-multimodal-c`):

```bash
.venv/bin/python -m iris.rag.compare_chunking evals/chunking/documenti \
    --questions evals/chunking/domande.jsonl --transcriptions evals/chunking/letture.json   # simulated, no key
.venv/bin/python -m iris.rag.compare_chunking FOLDER --questions FILE --live                # it costs money
```

- It compares `fixed`, `recursive` and `table` at 800 characters with an overlap of 100, and `table` at 1200; or those of
  `--policy strategy:size:overlap`, given at least twice. Each has an index of its own and each question a new
  conversation, all thrown away: your index, memory and conversations are not touched.
- A question is a line `{"id", "question", "cell": {"source_ref", "row", "column", "value"}, "accept"}`; `accept` lists
  alternatives, each made of texts that must all be in the answer. A row quoted or copied whole is not the value given, nor is
  what stands in the name of a source.
- For each chunking it prints the answers with the expected value, the citations that support it, those of the right document that
  do not, the segments; then where a value was lost, how many runs had a search result over `IRIS_MAX_TOOL_RESULT_TOKENS`, and a
  line for each question. It exits 1 when a document, the questions or a run failed; a run stopped by a limit is only an answer missing.
- Without `--live` the model and the embeddings are simulated and `--transcriptions` says what each page holds: it proves
  the command and decides nothing.
- **With `--live` the pages never read before go to the model, and the texts of the documents and the questions to OpenAI**: it says how
  many first. The runs are kept whole in a new file of `reports/chunking/` (git-ignored), written again after each one. A request
  that the service failed is sent again at most twice, after 5 and 20 seconds. A comparison
  with a failed run, or interrupted, is not complete and decides nothing.
- `evals/chunking/` is its corpus, drawn by `python -m tests.draw_chunking`; the suite does not read it.
- What each number means, the rule that chooses, written before the live comparison, and its results: `docs/chunking.md`. The one
  in use is `table` 1200/100 (`CHUNKING` in `iris/rag/ingest.py`). An index made with another goes on working, and the next
  `python -m iris.rag.ingest` cuts and embeds every document again; the pages already read are not sent again.

Demo of the page: the same page with a simulated model, so it needs no key and no network.

```bash
.venv/bin/python -m iris.demo_pagina           # then open http://localhost:8700
.venv/bin/python -m iris.demo_pagina --port 8800
```

- On standard error it says that the model is simulated and lists the requests to try: a search and
  a note, a reminder first refused and then set, a message that you are asked to send (the answer
  follows your choice), searches until the limit, a model that does not answer, a long story, a note
  and a message in the same Turn; then something to remember, a question on the documents, one on a
  table, a summary in PDF (asked again, you are asked before it is replaced), and any text with an image
  or a PDF attached: a PDF is read and cited, of an image only the name is told. Any other text gets an
  answer that says it is simulated. Each step takes a second, so that it can be followed.
- Four requests work on files: a file written with no question, that same file replaced and then
  deleted, each only with your yes, and a task with a Plan (`plan.md`) that ends in a PDF (asked
  again, you are asked before its two files are replaced). The answer follows your choice and what
  happened. Files are in a folder thrown away at the end.
- One request loads a Skill: the shopping list in `personal`, the minutes of a meeting in
  `professional`. Pass to the other Mode in `Impostazioni` and send it again: the other Skill is loaded
  and the answer is written in the way of that Mode. The demo starts in `personal` whatever your
  `IRIS_MODE` and `IRIS_IDENTITY` say.
- The Context budget is small: once the first seven requests are sent, in any order, the older
  messages are summarised and the page says so. Ctrl-C ends it with exit 0.

Page (`web-conversation`): the same conversation in a page of your browser, in Italian. It needs a
provider and its key, as the chat does.

```bash
.venv/bin/python -m iris.web                # then open http://localhost:8700
.venv/bin/python -m iris.web --port 8800 --verbose
```

- The command prints the address once the page can be opened, opens no browser and stays up until
  Ctrl-C. The conversation lives in the command, not in the page: reloading the page, closing it or
  opening a second one changes nothing.
- The conversation is saved in `IRIS_DB` each time IRIS finishes, and can be chosen again in the menu,
  also after the command is started again; notes, reminders, sent messages and the memory stay there too.
  The actions are simulated, but the files IRIS writes and deletes are real.
- The menu shows every feature IRIS will have; those not built yet are dimmed and do nothing. `In
  attesa` holds the message waiting for your answer, `Archivio` the reminders and notes of the
  conversation, `Posta in uscita` its messages, sent and not sent; both list also
  what was kept before this conversation. `Memoria` shows the Profile and the latest fifty Memories,
  `Conoscenza` the indexed documents with their dates, both read only. `Impostazioni` shows the Modes and
  the one in use, and how the ruled tables of PDFs are read. `File` lists the files
  of the folder where IRIS writes, yours too if you put any there, the newest first and at most 200, each
  with `Scarica`. Each has its own address (`#attesa`, `#archivio`, `#posta`, `#memoria`, `#conoscenza`, `#file`, `#esecuzioni`, `#valutazioni`), so Back works. On a phone the menu opens from the button at
  the top.
- What IRIS did for a request is told a step a call, folded under the answer once it ends. A file it created,
  replaced or changed is also under the answer, with `Scarica`; one it then deleted is left to the steps. The Plan of
  the request is under it, open while IRIS works and folded once it ends; `plan.md` is not among those files.
- `Impostazioni` changes the Mode of the open conversation, from the next request: messages, `Archivio`,
  memory and approvals stay (see [Modes and Skills](#modes-and-skills)). The name of the Mode is at the
  top of the page, and a line in the thread marks where it changed. A change is refused while IRIS works
  or waits for your answer, while the conversation could not be saved, when the choice cannot be saved, or for
  a Mode that cannot be read.
- The choice is kept in `IRIS_DB` for the Owner and holds when the command starts again. `--mode` and
  `IRIS_MODE` win over it, at each start; a kept Mode that cannot be used any more gives one warning and
  the default one.
- `Allega` chooses up to 4 images or PDFs for the next request; their names are above the box, each with a button that
  removes it. A file leaves the browser only when the request is sent, and a refusal leaves text and files where they were.
- `Tema` goes from the system's theme to the light one and to the dark one. The theme and the closed
  menu are the only things the browser keeps.
- Critical calls are asked in the page: before `send_message` the page shows the recipient and the
  whole text, and IRIS waits, with no limit of time, for `Invia a <name>` or `Non inviare`. Before a
  file is replaced or deleted it shows the path, size and date of the file, that the content is lost
  and the whole new text, and waits the same way. Each answer holds for that call only. A new
  conversation or Ctrl-C while one waits is a no; closing or reloading the page is not an answer. The other calls of the same Turn are carried out;
  after a denial IRIS answers without doing anything else.
- Who can use the page: any program and any user of this computer, with no password. No other
  device can: the command listens only on `127.0.0.1`, no option changes that, and requests that
  come from the pages of other sites are refused.
- Options: `--mode`, `--model`, `--identity`, `--max-turns`, `--max-seconds`, `--max-tokens` and `--budget` as
  for the chat; `--port`, a whole number from 1024 to 65535 (default 8700), has no variable in the
  environment. `--verbose` prints on standard error the provider, model, Mode and identity, the status of
  each call and, after each Run, `stop: ...` and the measures of the Context.
- Standard output holds only the address. Without `--verbose` standard error shows the warnings on
  the Context, as in the chat, and unexpected faults. Requests, answers and the text of a provider's
  error are never printed; the one exception is the effects at the end, which hold the
  text of the notes, reminders, messages sent and what was written in the memory, and the paths of the
  files written, with what was done to each.
- Ctrl-C ends the command within a few seconds, also while IRIS is working, with the effects of all
  its conversations and exit status 0; so does a standard output closed before the address is
  printed (e.g. `| true`). A configuration or identity error, an invalid port or one
  already in use prints one `iris: ...` line and exits 1. A missing sign-in known only at the first
  request is shown in the page, and the command goes on.

The correction loop demo needs no key and no network.

```bash
.venv/bin/python -m iris.demo_recupero            # one bad answer, then a valid one
.venv/bin/python -m iris.demo_recupero esempi     # 12 answers: which the parser accepts or refuses
.venv/bin/python -m iris.demo_recupero esaurito   # every attempt fails: OutputValidationError
```

The tools demo needs no key and no network: a scripted model asks for one call, and the Turn
runs for real on a new mock store. It prints the tools offered at each request, the roles of the
messages, each `tool` message's content, the answer and `messages sent: <n>`. Except for `chiedi`,
the answer to the approval question is simulated and shown (`simulated answer: n` or `y`).

```bash
.venv/bin/python -m iris.demo_strumenti             # a message to Marta: denied, 0 messages sent
.venv/bin/python -m iris.demo_strumenti approva     # the same message, approved: 1 message sent
.venv/bin/python -m iris.demo_strumenti lettura     # a search: read-only, nobody is asked
.venv/bin/python -m iris.demo_strumenti errore      # a reminder due "domani": the tool's error
.venv/bin/python -m iris.demo_strumenti segnaposto  # recall with nothing to find: []
.venv/bin/python -m iris.demo_strumenti chiedi      # you are really asked on the terminal (s/y)
.venv/bin/python -m iris.demo_ciclo               # a task of two steps: search, note, 3 Turns, completed
.venv/bin/python -m iris.demo_ciclo limite        # a model that never stops: max_turns after 3 Turns
.venv/bin/python -m iris.demo_ciclo diniego       # a denied message: denied
.venv/bin/python -m iris.demo_ciclo errore        # the provider fails: error
.venv/bin/python -m iris.demo_ciclo tempo         # a simulated clock past the time limit: max_time
.venv/bin/python -m iris.demo_ciclo costo         # a simulated usage past the token limit: max_cost
.venv/bin/python -m iris.demo_ciclo chiedi        # you are really asked on the terminal (s/y)
.venv/bin/python -m iris.demo_contesto             # the 30-exchange Conversation, compaction off and on: one table, the fact lost and where it is archived
.venv/bin/python -m iris.demo_contesto archivio  # a huge result archived, read back in part with read_archive
.venv/bin/python -m iris.demo_contesto ripartenza  # a Restart from a clean context: the Handoff, restarts: 1, the peak within the budget
.venv/bin/python -m iris.demo_contesto budget    # a request stopped by the context budget: 0 requests sent
```

Mock backend: the same operations give the same results, no key needed.

```bash
.venv/bin/python -m iris.mock_backend             # runs a fixed sequence twice; prints "Identical results: True"
```

## Modes and Skills

A **Mode** says which Identity IRIS has, which Skills it can load and which Tools it may use, and
nothing else: the Owner, what IRIS remembers, the approvals, the risk of each Tool and the limits are
the same in every Mode. Two ship, one file of `modes/` each: `personal`, the default (Skills
`journal` and `shopping-list`), and `professional` (Identity `SOUL.professional.md`, Skills
`meeting-notes` and `document-brief`).

```bash
.venv/bin/python -m iris.demo_modi                                   # no key, no network: the same two requests in both Modes
.venv/bin/python -m iris.agent_hello --mode professional "Sistema questi appunti: ..."   # needs a key
.venv/bin/python -m iris.chat --mode professional                    # needs a key
```

The demo shows, for a request that calls for a Skill and one that does not, what its scripted model
receives: the Identity and the first line of its tone, the Skills named, the one loaded, and the
tokens of the first request with the names alone and with every Skill whole. It reads neither the
environment nor `.env`, and keeps nothing.

**Choosing one**: `IRIS_MODE`, or `--mode` in `agent_hello`, `chat` and `iris.web`, with the precedence of
the other settings. In the page, `Impostazioni` changes it while IRIS runs; that choice is kept for the
page alone, for when no `--mode` nor `IRIS_MODE` says otherwise, and the terminal does not follow it.
`--identity` and `IRIS_IDENTITY` still win over the Identity of the Mode, in every Mode, whose
Skills and Tools stay. `agent_hello`, `chat`, `iris.web` and the evaluation suite work in the whole Mode;
`llm_hello` and `structured_hello` take its Identity, `tools_hello` its Identity and Tools, and none
of the three names a Skill. With `--verbose` the commands name the Mode. A saved Conversation taken
up with `--resume` goes on in the Mode in use now.

**Writing a Mode**: a file `modes/<name>.toml`, the name made of lowercase letters, digits and
hyphens, with these three keys, all needed and no other:

```toml
identity = "SOUL.md"                  # a file, from the root of the project
skills = ["shopping-list"]            # folders of iris/skills/; may be empty
tools = ["recall", "save_note"]       # what it may use; may be empty
```

`tools` takes among `recall`, `search_web`, `save_note`, `set_reminder`, `send_message`, `remember`,
`update_profile`, `search_docs`, `read_document`, `crea_documento`, `ls`, `glob`, `grep`, `read_file`, `write_file`,
`edit_file`, `delete_file` and `write_todos`. A Tool left out is not offered
to the model; those of the files and `crea_documento` are offered only by the commands with a workspace
(`agent_hello`, `chat`, `iris.web`). `read_archive`, and `load_skill` when the Mode has Skills, come by themselves and are
not listed. No code changes. A file that cannot be read, a key missing or unknown, a name listed
twice, a Skill or Tool that is not there, or an Identity that cannot be read: the command prints one
`iris: ` line and exits 1 before any request.

**Writing a Skill**: **read a Skill before you enable it: IRIS trusts it as it trusts its
Identity.** A Skill is a folder `iris/skills/<name>/` with a `SKILL.md` in the form of the Agent
Skills standard, and it is enabled by listing its name in a Mode.

```markdown
---
name: shopping-list
description: >-
  What it does and when to use it, with a request or two as the person would say them.
---

# The instructions, in Markdown
```

- `name` is that of the folder, at most 64 characters; `description` is not blank, at most 1024; the
  instructions are not empty; the files are UTF-8.
- Every request of a command that works in the whole Mode names the enabled Skills with their
  descriptions, and no more (`llm_hello`, `structured_hello` and `tools_hello` name none): the model loads the
  instructions with `load_skill` when a task calls for them. The description is what it decides by.
- Longer texts go in files directly in `resources/`, loaded one at a time by name: name them in the
  instructions where they are needed. Links, hidden files, folders and names that differ only by case
  are not resources.
- Other keys of the front matter, `allowed-tools` among them, are accepted and ignored: a Skill gives
  no permission, and a critical call is still asked to you. Scripts are never run.
- A loaded Skill is a Tool result like any other: one above `IRIS_MAX_TOOL_RESULT_TOKENS` is archived
  and read in part with `read_archive`, so keep the instructions short.
- Only the enabled Skills of the Mode are read; one that cannot be read stops a command that works in
  the whole Mode.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests never hit the network. Live tests (marked `live`, in `tests/live/test_live.py`) call the
real model, run once per provider (`openai`, `anthropic`), skip a provider without credentials,
are excluded by default, and run only on request:

```bash
.venv/bin/python -m pytest -m live
```

Two live tests cover the structured output (`spec-01`): `test_structured_answer` runs
`python -m iris.structured_hello --verbose` on a real question and checks that stdout validates as
an `AgentResponse`; `test_forced_correction` forces a non-conforming first answer, then checks that
the real model corrects it on the retry (exactly one real call), printing model, tokens and finish
reason for the run log.

Two live tests cover the tools (`spec-02`), each one run of `python -m iris.tools_hello --verbose`:
`test_tool_asked_for` asks for a reminder and checks `set_reminder done` and `reminder reminder-4`
on standard error; `test_denied_message` runs with `--nega` on a message request and checks
`send_message denied`, `[no effects]` and a non-empty answer. Standard error is printed for the
run log.

Every live run is recorded in `docs/live-runs.md`, failures included.

## Requirement map

Course spec: `spec-00_first_contact.md` (change `00-first-contact`).

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 / AC1 | entry point answers a question from the command line | `iris/llm_hello.py` | `tests/test_llm_hello.py::test_answer_printed`, `::test_unquoted_question_is_joined`; live: `tests/live/test_live.py::test_ac1_answer` |
| R2 / AC2 | common provider interface; the caller names no vendor | `iris/harness/gateway.py`, `iris/providers/openai_provider.py`, `iris/providers/anthropic_provider.py` | `tests/test_gateway.py` (`test_llm_provider_is_abstract`, `test_registered_provider_is_created_with_settings`, `test_importing_gateway_imports_no_vendor`, `test_anthropic_entry_is_lazy`), `tests/test_llm_hello.py::test_entry_point_references_no_vendor`, `::test_second_provider_needs_no_caller_change`, `tests/test_openai_provider.py::test_created_through_registry` |
| R3 / AC3 | canonical response: content, tool calls, usage, finish reason | `iris/schemas/llm.py`, translation in `iris/providers/openai_provider.py` | `tests/test_schemas.py::test_response_holds_content_usage_and_finish`, `tests/test_openai_provider.py::test_completed_answer_normalized`, `::test_truncated_maps_to_length`, `::test_filtered_maps_to_content_filter`, `::test_unknown_status_maps_to_other` |
| R4 / AC4 | identity from a versioned file into the system prompt | `iris/harness/prompt_loader.py`, `SOUL.md` | `tests/test_prompt_loader.py`, `tests/test_identity_files.py`, `tests/test_llm_hello.py::test_identity_content_in_system_prompt` |
| R5 / AC5 | replacing the identity changes behaviour, same code (PERSONALE vs UFFICIO) | `tests/fixtures/identity_a.md`, `identity_b.md` | `tests/test_llm_hello.py::test_two_identities_two_prompts`, `::test_edited_identity_picked_up`, `::test_identity_override`; live: `tests/live/test_live.py::test_ac5_markers` |
| R6 / AC6 | credentials and settings from configuration, none in the repo | `iris/config/`, `.env.example`, `.gitignore` | `tests/test_config.py`, `tests/test_repository.py`, `tests/test_llm_hello.py::test_starts_from_env_file`, `::test_no_key_anywhere`, `tests/test_openai_provider.py::test_missing_key_fails_before_client` |
| `anthropic-provider` | Anthropic provider, per-provider settings, live runs per provider | `iris/providers/anthropic_provider.py`, `iris/config/`, `tests/live/` | `tests/test_anthropic_provider.py`, `tests/test_config.py`, `tests/test_llm_hello.py`, `tests/test_live_collection.py` |

Course spec: `spec-01_structured_output.md` (change `01-structured-output`). The acceptance
criteria proven against a real model cite the live tests.

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 / AC6 | declared domain schemas (notes, reminders, contacts, the agent's answer); no mandatory field left unset | `iris/schemas/domain.py` | `tests/test_domain.py` (`test_valid_example_is_accepted`, `test_every_field_is_mandatory`, `test_null_is_refused`, `test_unknown_field_is_refused`) |
| R2 / AC1, AC2 | model text converted to the declared form; a non-conforming text gives a descriptive error, never an unhandled exception | `iris/harness/output_parser.py` (`parse`, `schema_instructions`) | `tests/test_output_parser.py` (`test_conforming_output`, `test_malformed_text_returns_an_error`, `test_parse_never_raises`, `test_schema_instructions`); live: `tests/live/test_live.py::test_structured_answer` |
| R3 / AC3 | retry with the error message in the context sent to the model | `iris/harness/output_parser.py` (`parse_with_retry`), `iris/structured_hello.py` | `tests/test_parse_with_retry.py` (`test_corrected_at_the_second_attempt`, `test_earlier_errors_stay_in_context`), `tests/test_structured_hello.py::test_corrected_answer`, `tests/test_demo_recupero.py::test_default`; live: `tests/live/test_live.py::test_forced_correction` |
| R4 / AC4 | attempts limited and configurable; the failure propagates | `iris/harness/output_parser.py` (`OutputValidationError`), `iris/structured_hello.py` (`--max-attempts`) | `tests/test_parse_with_retry.py` (`test_limit`, `test_default_limit`, `test_invalid_limit`), `tests/test_structured_hello.py` (`test_max_attempts`, `test_invalid_max_attempts`, `test_exhausted`), `tests/test_demo_recupero.py::test_exhausted` |
| R5 | local store of notes, reminders and contacts, starting from a known state | `iris/mock_backend/store.py`, `iris/mock_backend/seed.py` | `tests/test_store.py` (`test_initial_content`, `test_new_note`, `test_new_reminder`, `test_new_contact`) |
| R6 / AC5 | same initial state and operations, same results | `iris/mock_backend/store.py`, `iris/mock_backend/__main__.py` | `tests/test_store.py` (`test_repeated_sequence`, `test_reset`), `tests/test_mock_backend_main.py::test_identical` |
| structured command | `iris.structured_hello` prints the validated answer as JSON | `iris/structured_hello.py` | `tests/test_structured_hello.py` |

Course spec: `spec-02_tools_approval.md` (change `02-tools-approval`).

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 | a tool has a name, a description for the model, parameters and a risk level | `iris/schemas/tools.py`, `iris/tools/` | `tests/test_registry.py` (`test_register_refuses`, `test_register_refuses_critical_without_resolve`), `tests/test_tools.py::test_order_and_risks` |
| R2 | a registry holds the tools, offers them to the model and runs the requested calls | `iris/tools/registry.py`, `iris/harness/tool_turn.py` | `tests/test_registry.py` (`test_specs_keep_order_and_are_a_copy`, `test_valid_call`, `test_invalid_arguments_do_not_run`, `test_unknown_tool`), `tests/test_tool_turn.py::test_one_reminder_two_requests` |
| R3 | three risk levels: read-only, side effect, critical; the level decides the checks | `iris/schemas/tools.py`, `iris/gates/approval.py` | `tests/test_registry.py::test_risk`, `tests/test_approval.py` (`test_non_critical_tools_need_no_approval`, `test_critical_and_unknown_tools_need_approval`) |
| R4 | initial tools: recall, search (read-only), save a note, set a reminder (side effect), send a message (critical) | `iris/tools/` | `tests/test_tools.py` (`test_order_and_risks`, `test_search_web`, `test_save_note_without_tags`, `test_set_reminder`, `test_send_message`) |
| R5 | a critical call needs explicit human confirmation; without it nothing runs | `iris/gates/approval.py`, `iris/harness/tool_turn.py` | `tests/test_approval.py` (`test_request_passes_the_real_effect_and_returns_the_answer`, `test_terminal_approves_explicit_yes`, `test_terminal_denies_anything_else_after_one_read`, `test_no_terminal_denies_without_reading`), `tests/test_tools_hello.py::test_deny_without_asking` |
| R6 | on a denial the agent goes on and reports the real outcome | `iris/harness/tool_turn.py` | `tests/test_tool_turn.py` (`test_denied_message`, `test_reminder_then_denied_message`), `tests/test_tools_hello.py::test_message_denied` |
| R7 | the outcome of every run, successful or failed, returns to the model in one uniform form | `iris/harness/tool_turn.py`, `iris/tools/registry.py` | `tests/test_tool_turn.py` (`test_raising_tool_goes_to_the_model`, `test_outcome_status_values`), `tests/test_registry.py` (`test_failing_function`, `test_tool_error_keeps_problems`) |
| AC1 | a request that needs a tool gets a call with valid arguments | `iris/harness/tool_turn.py`, `iris/tools_hello.py` | `tests/test_tool_turn.py::test_one_reminder_two_requests`, `tests/test_tools_hello.py::test_reminder_asked_for`; live: `tests/live/test_live.py::test_tool_asked_for` (not yet run) |
| AC2 | each registered tool has a risk level coherent with its effect | `iris/tools/` | `tests/test_tools.py` (`test_order_and_risks`, `test_only_declared_part_of_the_store_changes`) |
| AC3 | a critical tool never runs without explicit approval | `iris/harness/tool_turn.py`, `iris/gates/approval.py` | `tests/test_tool_turn.py` (`test_denied_message`, `test_ambiguous_recipient_is_not_asked`, `test_only_handle_calls_executes_tools`), `tests/test_approval.py::test_request_denies_without_asking_when_there_is_no_effect` |
| AC4 | after a denial the agent completes the Turn saying the action was not done | `iris/harness/tool_turn.py` | `tests/test_tool_turn.py::test_denied_message`, `tests/test_tools_hello.py::test_message_denied`; live: `tests/live/test_live.py::test_denied_message` (not yet run) |
| AC5 | an error while running a tool returns to the model as an outcome and does not stop the Turn | `iris/harness/tool_turn.py`, `iris/tools/registry.py` | `tests/test_tool_turn.py::test_raising_tool_goes_to_the_model`, `tests/test_registry.py::test_failing_function` |
| AC6 | `recall` is registered, can be called and returns an empty result when there is nothing to find | `iris/tools/recall.py` | `tests/test_tools.py::test_recall_returns_nothing_even_when_a_note_matches` |
| tools command | `iris.tools_hello` runs one Turn and shows the effects | `iris/tools_hello.py`, `iris/harness/now.py` | `tests/test_tools_hello.py` |
| tools demo | `iris.demo_strumenti` shows a Turn with a scripted model: denied, approved, read-only, error, nothing to recall, asked | `iris/demo_strumenti.py` | `tests/test_demo_strumenti.py` |

Course spec: `spec-03_agent_loop.md` (change `03-agent-loop`). Live runs of the loop are written
and not yet run.

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 / AC1 | a Run asks, handles the calls, feeds the outcomes back and repeats until it stops | `iris/harness/agent.py`, `iris/harness/tool_turn.py` (`handle_calls`) | `tests/test_loop.py` (`test_two_step_task_completes_in_three_turns`, `test_third_request_holds_the_whole_conversation_in_order`, `test_answer_at_once_is_one_turn`), `tests/test_agent_hello.py::test_task_completed`; live: `tests/live/test_live_loop.py::test_two_step_task` |
| R2 / AC7 | the loop holds no rule on the request; the model proposes, the loop decides only whether a call runs | `iris/harness/agent.py` | `tests/test_loop_degenerate.py` (`test_same_request_different_proposals_run_each_models_tools`, `test_the_request_is_only_passed_on`), `tests/test_loop.py::test_loop_reaches_tools_only_through_handle_calls`, `tests/test_tool_turn.py::test_only_handle_calls_executes_tools` |
| R3 / AC3 | every Run ends with exactly one of six Stop reasons | `iris/schemas/run.py`, `iris/harness/agent.py` | `tests/test_run.py::test_stop_reason_values`, `tests/test_loop.py::test_every_stop_reason_is_reachable`, `tests/test_demo_ciclo.py::test_each_stop_reason` |
| R4 / AC2, AC3 | limits of turns (always), seconds and tokens, checked before each request | `iris/harness/turn_controller.py`, `iris/config/` | `tests/test_turn_controller.py`, `tests/test_loop.py` (`test_max_turns_three_with_endless_search`, `test_max_seconds_stops_before_the_second_request`, `test_max_tokens_stops_after_first_answer`, `test_no_time_or_token_limit_lets_a_long_run_finish`), `tests/test_loop_degenerate.py` (`test_model_repeating_the_same_call_stops_at_max_turns`, `test_model_alternating_two_calls_stops_at_max_turns`), `tests/test_config.py` |
| R5 / AC5, AC6 | a critical call is approved inside the loop; a denial is declared not done | `iris/harness/agent.py`, `iris/gates/approval.py` | `tests/test_loop.py` (`test_message_proposed_at_turn_two_and_denied_is_not_sent`, `test_denial_ends_with_a_request_without_tools`, `test_denial_at_last_turn_still_sends_final_request`), `tests/test_agent_hello.py::test_deny_without_asking`; live: `tests/live/test_live_loop.py::test_denied_message` |
| R6 / AC4, AC8 | a trace of each Turn and of the Run, with a `run_id` and times from an injectable clock | `iris/schemas/run.py`, `iris/harness/agent.py` | `tests/test_run.py`, `tests/test_loop.py` (`test_trace_fields_per_turn_and_summed_usage`, `test_two_runs_differ_and_duration_is_end_minus_start`, `test_fixed_clock_gives_that_instant_for_both_times`), `tests/test_agent_hello.py::test_trace` |
| R7 | an honest end: the program writes the final answer on a limit, an error or an incomplete answer | `iris/harness/agent.py` | `tests/test_loop.py` (`test_provider_error_after_two_turns_keeps_them`, `test_length_without_calls_is_an_error_with_partial_text`, `test_max_turns_two_lists_both_searches`, `test_denial_then_provider_error_gives_fixed_text`) |
| loop command | `iris.agent_hello` runs a Run, one line per Turn, `--trace` | `iris/agent_hello.py` | `tests/test_agent_hello.py` |
| loop demo | `iris.demo_ciclo` shows the six scenarios and `chiedi` with a scripted model | `iris/demo_ciclo.py`, `iris/harness/scripted.py` | `tests/test_demo_ciclo.py`, `tests/test_scripted.py` |

Course spec: `spec-04_context.md` (changes `04-context-a`, first half, and `04-context-b`, second
half: compaction, Protected messages, Restart, `iris.chat`; the rows of the second half come after
those of the first). Ids come from the change's
requirements; a requirement with no id has none in the change. The live run is written and not
yet run.

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 / AC5 | one owner builds the Context of every request from identity, request and Turns; the loop keeps no message | `iris/harness/context_manager.py`, `iris/harness/agent.py` | `tests/test_context_manager.py` (`test_roles_and_contents`, `test_build_is_repeatable`), `tests/test_loop.py::test_loop_builds_no_message_dictionary` |
| R1 / AC5 | the loop sends the earlier Turns through the built Context | `iris/harness/agent.py` | `tests/test_loop.py::test_third_request_holds_the_whole_conversation_in_order` |
| R2 / AC12 | stable prefix: identity and always-present texts first and unchanged; the date opens the person's message | `iris/harness/context_manager.py`, `iris/harness/now.py` | `tests/test_context_manager.py` (`test_identity_pinned_and_always_include`, `test_measures_reuse`), `tests/test_loop.py::test_every_request_holds_the_date_of_the_clock_in_the_persons_message` |
| R11 / AC13 | sixth Tool `read_archive`, read-only, in the agent loop only | `iris/tools/read_archive.py` | `tests/test_read_archive.py` |
| R5 | at most 5 extra items before the person's message, the last dropped first when short | `iris/harness/context_manager.py` | `tests/test_context_manager.py` (`test_extra_items_before_the_user_message`, `test_extra_dropped_from_the_last_over_budget`) |
| R6 / AC6 | budget, result threshold and always-present texts are values of the policy | `iris/schemas/context.py`, `iris/config/` | `tests/test_context_schemas.py`, `tests/test_config.py` (`test_context_limits_defaults`, `test_result_threshold_below_minimum`) |
| R7 | measures of each request and of the Run | `iris/schemas/context.py`, `iris/harness/context_manager.py` | `tests/test_context_manager.py` (`test_measures_reuse`, `test_tools_count_and_failed_build_adds_no_measure`) |
| R9 / AC8 | no request over the budget: an explicit error, the Run stops (`error`, or `denied` after a Denial) | `iris/harness/context_manager.py`, `iris/harness/agent.py` | `tests/test_context_manager.py::test_budget_exact_and_one_less`, `tests/test_loop.py` (`test_identity_over_budget_sends_nothing`, `test_second_request_over_budget_keeps_the_first_turn`, `test_limits_are_checked_before_the_context_is_built`, `test_denial_then_final_request_over_budget_stops_denied`) |
| R10 / AC9, AC14 | an oversized result is archived once and replaced by an Excerpt | `iris/harness/context_manager.py`, `iris/harness/context_archive.py` | `tests/test_context_manager.py` (`test_threshold_is_strict`, `test_excerpt_text_and_follow_on_read`, `test_five_builds_one_save_and_prefix_counts_excerpt`), `tests/test_loop.py::test_archive_holds_one_copy_of_a_large_result` |
| R11 / AC9, AC13, AC14 | a portion is readable by reference as the archived lines; long lines split; reads bounded; explicit errors | `iris/harness/context_archive.py`, `iris/tools/read_archive.py` | `tests/test_context_archive.py`, `tests/test_read_archive.py` |
| token estimate | `ceil(UTF-8 bytes / 3)`, one rule | `iris/harness/tokens.py` | `tests/test_tokens.py` |
| failed archiving | an archive that fails changes nothing: the result stays whole | `iris/harness/context_manager.py` | `tests/test_context_manager.py::test_failing_save_keeps_whole_warns_and_retries` |
| results that can be sent | unpaired surrogates in a Tool result become `U+FFFD` | `iris/tools/registry.py` | `tests/test_registry.py::test_lone_surrogates_in_a_result_become_replacement_characters`, `tests/test_tool_turn.py::test_second_request_encodes_when_a_tool_returns_a_surrogate` |
| context limits | `IRIS_CONTEXT_MAX_TOKENS`, `IRIS_MAX_TOOL_RESULT_TOKENS` (minimum 500), `IRIS_COMPACT_THRESHOLD`, `IRIS_KEEP_RECENT`, named in errors | `iris/config/` | `tests/test_config.py` |
| context measures | `agent_hello --verbose` and `--trace` show the measures | `iris/agent_hello.py` | `tests/test_agent_hello.py` (`test_verbose_shows_the_context_measures`, `test_trace_holds_the_measures`, `test_restart_in_the_measures_and_the_trace`, `test_context_over_budget`) |
| context demo | `iris.demo_contesto` with a scripted model: no argument compares compaction off and on over the 30 exchanges (table, first fact lost, its archive reference; the table is in `docs/context.md`); `archivio` an archived result read back in part; `ripartenza` a Restart with its Handoff; `budget` a request stopped by the budget | `iris/demo_contesto.py`, `docs/context.md` | `tests/test_demo_contesto.py` (`test_default_compares_the_configurations_in_one_table`, `test_default_names_the_lost_fact_and_the_archive_holds_it`, `test_restart_shows_the_handoff_and_the_measures`, `test_the_document_holds_the_output_of_the_demo`) |
| compaction and Restart in the command | `agent_hello` builds the manager with `context_policy(settings)`, the summary request and the risk of each Tool | `iris/agent_hello.py` | `tests/test_agent_hello.py` (`test_compaction_is_shown_only_with_verbose`, `test_restart_is_shown_once_by_default`) |
| context warnings | one line for a failed archiving or summary and for each Restart, whatever the options; compactions only with `--verbose` | `iris/run_output.py` (`context_log`) | `tests/test_agent_hello.py` (`test_restart_is_shown_once_by_default`, `test_failed_summary_is_one_line_and_the_run_goes_on`, `test_handlers_and_levels_are_restored_without_verbose`) |
| budget and threshold too close | a warning before the Run when the result threshold is above half the budget | `iris/run_output.py` (`limits_warning`) | `tests/test_agent_hello.py` (`test_limits_warning_when_the_threshold_is_above_half_the_budget`, `test_no_limits_warning_at_4000_or_by_default`) |
| chat | one Conversation at the terminal, one Run per line on one store and Archive; only the answers on stdout; piped input never answers an approval question | `iris/chat.py` | `tests/test_chat.py` (`test_second_request_builds_on_the_first`, `test_chat_goes_on_after_an_error`, `test_piped_input_denies_a_critical_call_and_keeps_the_next_line`) |
| chat marks and commands | `!` protects a message for the whole chat; `/context`, `/exit`; an unknown command is not sent | `iris/chat.py` | `tests/test_chat.py` (`test_protected_message_survives_a_compaction`, `test_measures_on_request`, `test_unknown_command`) |
| end of the chat | `/exit`, end of input and Ctrl-C end with the effects and exit 0; Ctrl-C at the approval question denies | `iris/chat.py` | `tests/test_chat.py` (`test_effects_at_the_end`, `test_interrupted_while_working`, `test_interrupted_at_the_approval_question`, `test_pty_interruption_denies_at_the_question_and_ends_at_the_prompt`) |
| chat options and budget | `--budget`, measures with `--verbose`, a suggestion when the Context does not fit | `iris/chat.py` | `tests/test_chat.py` (`test_tight_budget`, `test_measures_after_every_answer_with_verbose`, `test_no_option_approves`, `test_too_much_protected_content`) |
| R3 / AC3 | a marked message, and every Turn with a critical call performed or denied, survives every reduction word for word | `iris/harness/context_manager.py`, `iris/chat.py` | `tests/test_context_compaction.py` (`test_marked_request_survives_two_compactions`, `test_protected_turns_stay_word_for_word`), `tests/test_chat.py::test_protected_message_survives_a_compaction` |
| R4 / AC1, AC2, AC11 | compaction above the share of the budget: the older part becomes one summary, the latest `keep_recent` messages stay identical; over 30 exchanges every request stays within the budget and the instruction and the three facts are kept | `iris/harness/context_manager.py`, `iris/harness/compaction.py`, `iris/harness/sample.py` | `tests/test_long_conversation.py` (`test_on_compacts_within_the_budget_without_restarting`, `test_on_keeps_the_instruction_and_the_three_facts`), `tests/test_context_compaction.py` (`test_recent_messages_are_identical`, `test_summary_comes_right_after_the_head`, `test_share_is_strict_and_counts_the_tools`, `test_failed_summary_leaves_the_context_whole`), `tests/test_compaction.py` (`test_split_recent_extends_to_group_start`, `test_summary_request_shape`) |
| R4 / AC4 | compaction lowers the tokens and the peak, measured without external tools, with the reused prefix | `iris/harness/context_manager.py`, `iris/schemas/context.py` | `tests/test_long_conversation.py` (`test_on_costs_less_than_off`, `test_prefix_reused_after_each_compaction_is_only_tools_and_head`, `test_aggressive_loses_a_fact_found_in_the_archive`), `tests/test_context_compaction.py::test_measures_of_the_summaries` |
| R8 / AC7 | a call and its outcomes are one group: kept whole or replaced whole; no orphan outcome, no call still waiting is removed; a protected item makes its whole group protected | `iris/harness/compaction.py`, `iris/harness/context_manager.py` | `tests/test_compaction.py` (`test_groups_sizes`, `test_is_pending`, `test_split_pending_and_pinned_groups_are_kept_whole`, `test_split_same_call_id_stays_with_its_call`, `test_split_keeps_group_with_fewer_outcomes_than_calls`), `tests/test_context_compaction.py` (`test_group_across_the_cut_stays_whole`, `test_pending_group_stays`), `tests/test_context_restart.py::test_pending_turn_is_not_compacted_then_kept` |
| R12 / AC10 | what a summary replaces is archived whole first and the summary names the reference, so a fact it omits can be read back | `iris/harness/context_manager.py`, `iris/harness/context_archive.py` | `tests/test_context_compaction.py` (`test_fact_missing_from_the_summary_is_in_the_archive`, `test_failed_archive_asks_for_no_summary`), `tests/test_long_conversation.py::test_aggressive_loses_a_fact_found_in_the_archive` |
| R13 / AC15 | when the Context is still over the budget, between Turns and with no call waiting, the next request starts clean (identity, Protected messages, goal, Handoff), within the budget, the previous Context archived whole; the Run goes on | `iris/harness/context_manager.py`, `iris/harness/agent.py` | `tests/test_context_restart.py` (`test_restart_from_a_clean_context_and_the_previous_one_is_archived`, `test_restart_after_a_compaction_that_is_not_enough`, `test_protected_turn_of_the_run_in_progress_appears_once_with_its_outcomes`), `tests/test_loop.py::test_run_goes_on_after_a_restart`, `tests/test_chat.py::test_restart_is_shown_without_options_and_the_chat_goes_on` |
| R13 / AC16 | in the Handoff, `done` lists exactly the actions performed with their outcome, from the record and not from the model, even when the estimate claims an action never done | `iris/harness/context_manager.py`, `iris/harness/compaction.py` | `tests/test_context_restart.py` (`test_handoff_lists_only_real_actions`, `test_what_was_produced`, `test_actions_of_earlier_requests_survive_two_restarts`), `tests/test_compaction.py` (`test_handoff_message_full`, `test_action_line_short_and_statuses`) |
| R13 / AC17 | when even the clean Context exceeds the budget, or a call is waiting, `ContextBudgetExceeded`, no request to the provider, an `error` outcome, and no Restart | `iris/harness/context_manager.py`, `iris/harness/agent.py` | `tests/test_context_restart.py` (`test_protected_messages_above_the_budget`, `test_pending_call_prevents_the_restart`, `test_nothing_is_archived_for_a_clean_context_then_refused`), `tests/test_chat.py::test_too_much_protected_content` |
| context live run | the model finds a detail in an archived result; estimate and reported tokens printed | `tests/live/test_live_context.py` | not in the default run (`-m live`) |
| long conversation live run | a real model holds the 30-exchange Conversation with the tight budget; peak, total, summaries, facts kept and cached tokens printed | `tests/live/test_live_long_context.py`, `tests/live/cached_tokens.py` | `tests/test_live_cached_tokens.py`; the live test is not in the default run (`-m live`) |
| 05-memory R1 to R4, R6 / AC1 to AC4 | Memories with kind, origin and date survive the program; recall within a limit, relevant then recent | `iris/harness/memory.py`, `iris/schemas/memory.py` | `tests/test_memory.py` |
| 05-memory R5, R9 / AC6, AC9, AC10 | Memories only through `recall`; the Profile in every request, changed by `update_profile` | `iris/tools/`, `iris/harness/context_manager.py` | `tests/test_memory_tools.py`, `tests/test_kept.py` |
| 05-memory R7 / AC5 | one file, readable with a SQLite client | `iris/harness/database.py` | `tests/test_memory.py` (`test_file_is_readable_with_a_client`) |
| 05-memory R8 / AC7 | each Owner apart, the filter before the limit; `PermissionError` for another's Profile | `iris/harness/memory.py` | `tests/test_memory.py` (`test_owner_filter_comes_before_the_limit`, `test_profile_of_someone_else_is_refused`) |
| 05-memory R2 / AC7, AC8 | a conversation saved for its Owner comes back after a restart with its archive; a new one has neither | `iris/harness/state_manager.py`, `iris/harness/context_manager.py` (`resume`), `iris/chat.py` | `tests/test_state_manager.py`, `tests/test_context_resume.py`, `tests/test_saved_chat.py` |
| 05-memory-b, page | saves by itself, saved conversations in the menu | `iris/live_conversation.py`, `iris/web/` | `tests/test_web_saved.py` |
| 06-verification R14, R15 / AC16, AC17, AC18 | a budget in tokens and dollars, used up for good; a missing price is unknown, never zero | `iris/harness/budget.py`, `iris/harness/agent.py`, `iris/accounts.py` | `tests/test_budget.py` |
| 06-verification R6, R7 / AC7 | every run recorded, summary of a period, a trace turn by turn | `iris/runtime/telemetry.py` | `tests/test_telemetry.py` |
| 06-verification-a, page | view `Esecuzioni`: the last seven days, the latest fifty runs, each turn by turn; a stop at the spending limit | `iris/web/view.py`, `iris/web/server.py`, `iris/web/static/` | `tests/test_web_runs.py` |
| 06-verification-b, page | view `Valutazioni`: the latest twenty reports, each with its cases | `iris/web/view.py`, `iris/web/server.py`, `iris/web/static/` | `tests/test_web_reports.py` |
| 06-verification R9–R13 / AC9–AC15 | a goal declared finished is checked: evidence, checks, judge | `iris/verification/` | `tests/test_verification.py`, `tests/test_suite_command.py` |
| 06-verification R1–R5, R8 / AC1–AC6, AC8 | cases on result and path, suite, reports | `evals/`, `iris/schemas/eval.py`, `iris/runtime/verification.py`, `iris/runtime/cases.py`, `iris/runtime/reports.py` | `tests/test_evaluation.py`, `tests/test_suite_command.py` |
| 07-framework-rag R1–R3 / AC1, AC2, AC17, AC18 | the loop runs on LangChain's agent (`create_agent` then, now inside deepagents: see 09-deep-agent-skills) with the outcomes it had before; calls take effect in the order proposed; nothing is asked once the budget is used up; nothing is sent to a tracing service | `iris/harness/agent.py`, `iris/harness/loop.py` | `tests/test_loop.py` (unchanged, but for the two that read the source), `tests/test_agent.py`, `tests/test_equivalence.py` |
| 05-memory-a, page | view `Memoria`, what was kept before the conversation | `iris/web/view.py`, `iris/web/static/` | `tests/test_web_memory.py` |
| 05-memory R10 / AC11 | notes, reminders, contacts and messages survive the program | `iris/mock_backend/sqlite_store.py`, `iris/kept.py` | `tests/test_store.py`, `tests/test_sqlite_store.py` |
| 07-framework-rag R4, R5, R8, R11, R12 / AC4, AC7–AC10, AC14, AC15, AC19 | documents segmented and indexed with their date; search by meaning above a threshold, since a date | `iris/rag/`, `iris/schemas/knowledge.py`, `iris/providers/openai_embeddings.py` | `tests/test_ingest.py`, `tests/test_retriever.py` |
| 07-framework-rag R6, R7, R13 / AC3, AC5, AC6, AC16 | `search_docs`, citations checked by the program, the version in force | `iris/tools/search_docs.py`, `iris/rag/citations.py`, `evals/07-versioni-di-un-documento.json` | `tests/test_search_docs.py`, `tests/test_evaluation.py` |
| 07-framework-rag R9 / AC10, AC11, AC12 | Memories found by meaning, by words without a vector of the model in use | `iris/harness/memory.py`, `iris/kept.py` | `tests/test_memory_meaning.py` |
| 07-framework-rag R10 / AC13 | real web search behind the same tool, chosen by configuration | `iris/real/`, `iris/providers/openai_web_search.py` | `tests/test_web_search.py`, `tests/test_web_pages.py` |
| 08-multimodal R1 / AC1 | images in the messages, in the context, in the saved conversations | `iris/schemas/media.py`, `iris/harness/images.py`, `iris/files.py`, `iris/harness/context_manager.py` | `tests/test_media.py`, `tests/test_files.py`, `tests/test_context_images.py` |
| 08-multimodal R2, R3, R7 / AC2, AC3 | two Readings, chosen by a documented rule, with their cost | `iris/harness/multimodal.py`, `iris/harness/pdf.py`, `docs/reading.md` | `tests/test_multimodal.py`, `tests/test_demo_multimodale.py` |
| 08-multimodal R4, R5 / AC4 | PDFs and images indexed, found and cited by page | `iris/rag/ingest.py`, `iris/rag/citations.py` | `tests/test_ingest_media.py` |
| 08-multimodal R6 / AC6 | `read_document`, read only, inside the files of the Owner | `iris/tools/read_document.py` | `tests/test_read_document.py` |
| 08-multimodal R8 / AC7, AC8 | a folder of each Owner for what IRIS produces, made when first needed; no path leaves it | `iris/workspace/workspace.py` | `tests/test_workspace.py` |
| 08-multimodal R9 / AC7, AC9 | the boundary is in the Tool: a refused path is an error outcome, the Owner is not an argument, the read-only view writes nothing | `iris/workspace/workspace.py`, `iris/tools/documents.py` | `tests/test_workspace.py`, `tests/test_documents.py` (`test_names_refused`, `test_the_owner_is_not_an_argument`, `test_on_the_read_only_view`) |
| 08-multimodal R10 / AC10, AC11 | a PDF or DOCX from Markdown, its accents and `€` intact; a name already there is refused | `iris/tools/documents.py`, `iris/harness/typeset.py` | `tests/test_documents.py` (`test_both_formats`, `test_the_same_name`), `tests/test_typeset.py` |
| 08-multimodal R11 / AC12, AC13 | chunkings compared on tables by answers and supporting citations, without a key or live | `iris/rag/compare_chunking.py`, `iris/rag/cell_answers.py`, `iris/rag/support.py`, `evals/chunking/` | `tests/test_compare_chunking.py`, `tests/test_cell_answers.py`, `tests/test_support.py`, `tests/test_chunking_corpus.py` |
| 08-multimodal-a, page | `Allega`, names in the request, sources with their page | `iris/web/server.py`, `iris/web/view.py`, `iris/web/static/` | `tests/test_web_attachments.py` |
| 08-multimodal-b, page | view `File`, files under an answer, their download | `iris/web/server.py`, `iris/web/view.py`, `iris/web/static/` | `tests/test_web_files.py` |
| 09-deep-agent-skills R1, R2 / AC1, AC2, AC9, AC10, AC14 | the loop runs on `create_deep_agent` with the same behaviour, tools, approval, limits and traces; the parts of deepagents stay off; the suite can run on the minimal harness | `iris/harness/deep_agent.py`, `iris/harness/agent.py`, `iris/harness/loop.py`, `iris/runtime/verification.py` | `tests/test_deep_agent.py`, `tests/test_loop.py`, `tests/test_equivalence.py`, `tests/test_suite_command.py` |
| 09-deep-agent-skills R15 / AC24 | the tokens of the context measured on both harnesses, with the report of the migration | `iris/runtime/compare_harness.py`, `docs/harness-migration.md`, `docs/harness-before.json` | `tests/test_compare_harness.py` |
| 09-deep-agent-skills R6 / AC6 | a Mode is one file with its Identity, Skills and Tools; changing or adding one changes no code; a broken one is refused | `iris/config/profiles.py`, `iris/modes.py`, `modes/` | `tests/test_profiles.py`, `tests/test_modes.py`, `tests/test_config.py` |
| 09-deep-agent-skills R7 / AC5, AC9 | two Modes ship and answer apart; memory, approvals and the saved Conversation stay | `modes/`, `SOUL.professional.md`, `iris/agent_hello.py`, `iris/chat.py` | `tests/test_shipped_modes.py`, `tests/test_agent_hello.py` (`test_two_modes_two_answers`, `test_the_memory_is_the_same_in_both_modes`, `test_a_message_is_approved_in_both_modes`), `tests/test_saved_chat.py::test_saved_in_one_mode_and_resumed_in_another` |
| 09-deep-agent-skills R3 | Skills in the form of the standard, read as text; `allowed-tools` and scripts do nothing | `iris/skills/` | `tests/test_skills.py`, `tests/test_shipped_modes.py`, `tests/test_modes.py::test_allowed_tools_of_a_skill_changes_no_tool_and_no_approval` |
| 09-deep-agent-skills R4 / AC3, AC4 | the request names the Skills; instructions and resources only when loaded | `iris/skills/`, `iris/tools/load_skill.py`, `iris/modes.py`, `iris/harness/deep_agent.py` | `tests/test_agent_hello.py` (`test_a_skill_is_loaded_only_when_asked_for`, `test_a_request_that_needs_no_skill_holds_no_instructions`), `tests/test_skills.py`, `tests/test_deep_agent.py`, `evals/08-lista-della-spesa.json`, `evals/09-promemoria-senza-skill.json` |
| 09-deep-agent-skills R6 / AC9, page | `Impostazioni` shows the Modes and changes that of the open Conversation; the choice is kept, and `--mode` or `IRIS_MODE` wins over it | `iris/web/`, `iris/kept.py`, `iris/live_conversation.py` | `tests/test_web_server.py`, `tests/test_web_view.py`, `tests/test_web_static.py`, `tests/test_web_command.py`, `tests/test_web_saved.py`, `tests/test_kept.py` |
| Page demo, Modes | the demo of the page loads a Skill and answers in the way of the Mode in use | `iris/demo_pagina.py` | `tests/test_demo_pagina.py` |
| Page demo, files | the demo of the page writes, replaces and deletes a file, each change with its question, and follows a Plan that ends in a document | `iris/demo_pagina.py` | `tests/test_demo_pagina.py` |
| Modes demo | `iris.demo_modi` with a scripted model: what the model receives in each Mode, and what naming the Skills saves | `iris/demo_modi.py` | `tests/test_demo_modi.py` |
| Files demo | `iris.demo_file` with a scripted model: a file created with no question, a replacement denied and one approved, a deletion, a path that leads outside, a task with its Plan that ends in a document | `iris/demo_file.py` | `tests/test_demo_file.py` |
| 09-deep-agent-skills R11, page | the question before a file is replaced or deleted and its outcome; the Plan of a request; the files under its answer; a step for each file Tool | `iris/web/view.py`, `iris/web/texts.py`, `iris/web/static/` | `tests/test_web_view.py`, `tests/test_web_files.py`, `tests/test_web_static.py` |
| 07-framework-rag-b, page | view `Conoscenza`, sources under an answer | `iris/web/view.py`, `iris/web/static/` | `tests/test_web_knowledge.py` |
