# iris-app

IRIS is a personal and office agentic assistant, built one step at a time. At this step
(`00-first-contact`) it does one thing: you ask one question on the command line, IRIS sends it
to a language model through a provider-neutral gateway, with its identity (`SOUL.md`) as system
prompt, and prints one answer.

## Setup

Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Where `ensurepip` is missing (as on some Debian/Ubuntu hosts), create the environment with uv
instead of the first command:

```bash
uv venv --seed .venv
```

As an alternative to the editable install, `pip install -r requirements.txt` installs the
dependencies (`openai`, `anthropic`, `pydantic`, `pytest`).

Runtime dependencies: `openai`, `anthropic`, `pydantic`. Dev dependency: `pytest`. Nothing else.

## Configuration

```bash
cp .env.example .env     # then edit .env; it is git-ignored, never commit it
```

| Setting | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none (required for `openai`) | API key of the OpenAI provider |
| `ANTHROPIC_API_KEY` | none | API key of the Anthropic provider; if unset, the Anthropic SDK's own credential chain applies (`ANTHROPIC_AUTH_TOKEN` in the environment, not in `.env`, or a sign-in made with `ant auth login`) |
| `IRIS_MODEL` | per provider: `gpt-6-luna` for `openai`, `claude-opus-5-5` for `anthropic` | model name |
| `IRIS_IDENTITY` | the project's `SOUL.md`, whatever the current directory | identity file; an explicit relative path is resolved against the current directory |
| `IRIS_PROVIDER` | `openai` | provider name in the gateway registry |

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
.venv/bin/python -m iris.llm_hello --verbose "Chi sei?"      # provider, model, identity and tokens on stderr
.venv/bin/python -m iris.llm_hello --model gpt-6.1-sol "Chi sei?"
.venv/bin/python -m iris.llm_hello --identity tests/fixtures/identity_a.md "Chi sei?"
.venv/bin/python -m iris.llm_hello --identity tests/fixtures/identity_b.md "Chi sei?"
```

Structured output (`01-structured-output`): the correction loop demo needs no key and no network.

```bash
.venv/bin/python -m iris.demo_recupero            # one bad answer, then a valid one
.venv/bin/python -m iris.demo_recupero esempi     # 12 answers: which the parser accepts or refuses
.venv/bin/python -m iris.demo_recupero esaurito   # every attempt fails: OutputValidationError
```

Mock backend: the same operations give the same results, no key needed.

```bash
.venv/bin/python -m iris.mock_backend             # runs a fixed sequence twice; prints "Identical results: True"
```

The two fixture identities make the same question answered differently: A declares the marker
`PERSONALE`, B declares `UFFICIO`. An unquoted question is joined with spaces. On a configuration
or provider error the command prints one `iris: ...` line on stderr and exits 1. Without a key it
fails before any network call.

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
| R6 / AC6 | credentials and settings from configuration, none in the repo | `iris/config.py`, `.env.example`, `.gitignore` | `tests/test_config.py`, `tests/test_repository.py`, `tests/test_llm_hello.py::test_starts_from_env_file`, `::test_no_key_anywhere`, `tests/test_openai_provider.py::test_missing_key_fails_before_client` |
| `anthropic-provider` | Anthropic provider, per-provider settings, live runs per provider | `iris/providers/anthropic_provider.py`, `iris/config.py`, `tests/live/` | `tests/test_anthropic_provider.py`, `tests/test_config.py`, `tests/test_llm_hello.py`, `tests/test_live_collection.py` |
