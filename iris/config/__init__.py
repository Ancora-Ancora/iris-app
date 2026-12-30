"""Settings: command line > environment > .env file > default."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import iris
from iris.schemas.llm import Price
from iris.schemas.context import MIN_TOOL_RESULT_TOKENS, ContextPolicy
from iris.schemas.media import ExtractMode

PROJECT_ROOT: Path = Path(iris.__file__).resolve().parent.parent

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_MODELS: dict[str, str] = {"openai": "gpt-6-luna", "anthropic": "claude-opus-5-5"}
API_KEY_VARIABLES: dict[str, str] = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
DEFAULT_IDENTITY = "SOUL.md"
DEFAULT_PROVIDER = "openai"
DEFAULT_MODE = "personal"
# Part of the program, not settings of the person: tests replace them.
MODES_FOLDER: Path = PROJECT_ROOT / "modes"
SKILLS_FOLDER: Path = PROJECT_ROOT / "iris" / "skills"
DEFAULT_DB = Path("data") / "iris.sqlite3"  # in the project; git-ignored
DEFAULT_DOCS = Path("documenti")  # in the project; git-ignored
DEFAULT_INDEX = Path("data") / "knowledge"
DEFAULT_FILES = Path("data") / "files"
DEFAULT_READINGS = Path("data") / "readings"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_MIN_SCORE = 0.3  # right for the default model; to be tuned again for another
DEFAULT_OWNER = "local"
SIMULATED_WEB_SEARCH, REAL_WEB_SEARCH = "simulated", "openai"
DEFAULT_MAX_TURNS = 8
_CONTEXT_DEFAULTS = ContextPolicy()
_DIGITS = re.compile(r"[0-9]+")
_AMOUNT = re.compile(r"[0-9]{1,9}(\.[0-9]{1,12})?")  # dollars
_SCORE = re.compile(r"-?[0-9]+(\.[0-9]+)?")
_SHARE = re.compile(r"[0-9]+(\.[0-9]+)?")


class ConfigError(Exception):
    """Configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    model: str
    identity_path: Path | None  # None: the Identity of the Mode
    identity_label: str
    provider: str
    max_turns: int = DEFAULT_MAX_TURNS
    max_seconds: int | None = None
    max_tokens: int | None = None
    context_max_tokens: int = _CONTEXT_DEFAULTS.max_tokens
    max_tool_result_tokens: int = _CONTEXT_DEFAULTS.max_tool_result_tokens
    compact_threshold: float = _CONTEXT_DEFAULTS.compact_threshold
    keep_recent: int = _CONTEXT_DEFAULTS.keep_recent
    db_path: Path = PROJECT_ROOT / DEFAULT_DB
    user: str = DEFAULT_OWNER
    budget_max_tokens: int | None = None
    budget_max_cost: Decimal | None = None
    prices: Mapping[str, Price] = field(default_factory=dict)
    embedding_key: str | None = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    retrieval_min_score: float = DEFAULT_MIN_SCORE
    docs_path: Path = PROJECT_ROOT / DEFAULT_DOCS
    index_path: Path = PROJECT_ROOT / DEFAULT_INDEX
    files_path: Path = PROJECT_ROOT / DEFAULT_FILES
    readings_path: Path = PROJECT_ROOT / DEFAULT_READINGS
    web_search: str = SIMULATED_WEB_SEARCH
    ruled_tables: ExtractMode = ExtractMode.VISUAL
    mode: str | None = None  # None: nobody chose, and DEFAULT_MODE applies
    modes_path: Path = MODES_FOLDER
    skills_path: Path = SKILLS_FOLDER


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; a missing file gives an empty dict."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError:
        raise ConfigError(f"{path} is not valid UTF-8") from None
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from None
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def _first(*candidates: str | None) -> str | None:
    for value in candidates:
        if value:
            return value
    return None


def _read_prices(text: str) -> dict[str, Price]:
    """`model=input/output`, separated by commas, in dollars per million tokens."""
    prices: dict[str, Price] = {}
    for item in text.split(","):
        model, _, amounts = (part.strip() for part in item.rpartition("="))
        values = [amount.strip() for amount in amounts.split("/")]
        if not model or model in prices or len(values) != 2 or not all(map(_AMOUNT.fullmatch, values)):
            raise ConfigError("IRIS_PRICES must hold model=input/output, separated by commas, each model once")
        prices[model] = Price(*map(Decimal, values))
    return prices


def load_settings(
    cli_overrides: Mapping[str, str | None] | None = None,
    environ: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> Settings:
    cli = cli_overrides or {}
    env = os.environ if environ is None else environ
    file_values = parse_env_file(Path(".env") if env_file is None else env_file)

    def pick(name: str, cli_key: str | None = None) -> str | None:
        return _first(cli.get(cli_key) if cli_key else None, env.get(name), file_values.get(name))

    identity = pick("IRIS_IDENTITY", "identity")
    if identity:
        identity_path, identity_label = Path(identity), identity
    else:
        identity_path, identity_label = PROJECT_ROOT / DEFAULT_IDENTITY, DEFAULT_IDENTITY

    provider = pick("IRIS_PROVIDER") or DEFAULT_PROVIDER

    def limit(name: str, cli_key: str | None = None) -> int | None:
        raw = pick(name, cli_key)
        if raw is None:
            return None
        if not raw.isdecimal() or int(raw) <= 0:
            raise ConfigError(f"{name} must be a whole number greater than 0")
        return int(raw)

    max_turns = limit("IRIS_MAX_TURNS", "max_turns")
    max_seconds = limit("IRIS_MAX_SECONDS", "max_seconds")
    max_tokens = limit("IRIS_MAX_TOKENS", "max_tokens")

    context_max_tokens = limit("IRIS_CONTEXT_MAX_TOKENS", "context_max_tokens")
    result_tokens = limit("IRIS_MAX_TOOL_RESULT_TOKENS", None)
    if result_tokens is not None and result_tokens < MIN_TOOL_RESULT_TOKENS:
        raise ConfigError(f"IRIS_MAX_TOOL_RESULT_TOKENS must be at least {MIN_TOOL_RESULT_TOKENS}")

    threshold_raw = pick("IRIS_COMPACT_THRESHOLD")
    if threshold_raw is None:
        compact_threshold = _CONTEXT_DEFAULTS.compact_threshold
    else:
        if not _SHARE.fullmatch(threshold_raw) or float(threshold_raw) > 1:
            raise ConfigError("IRIS_COMPACT_THRESHOLD must be a number from 0 to 1")
        compact_threshold = float(threshold_raw)

    keep_raw = pick("IRIS_KEEP_RECENT")
    if keep_raw is None:
        keep_recent = _CONTEXT_DEFAULTS.keep_recent
    else:
        if not _DIGITS.fullmatch(keep_raw):
            raise ConfigError("IRIS_KEEP_RECENT must be a whole number, 0 or more")
        keep_recent = int(keep_raw)

    cost_raw = pick("IRIS_BUDGET_MAX_COST")
    if cost_raw is not None and not (_AMOUNT.fullmatch(cost_raw) and Decimal(cost_raw) > 0):
        raise ConfigError("IRIS_BUDGET_MAX_COST must be a number of dollars above 0, like 0.05")

    score_raw = pick("IRIS_RETRIEVAL_MIN_SCORE")
    if score_raw is not None and not (_SCORE.fullmatch(score_raw) and -1 <= float(score_raw) <= 1):
        raise ConfigError("IRIS_RETRIEVAL_MIN_SCORE must be a number from -1 to 1")

    search = pick("IRIS_WEB_SEARCH") or SIMULATED_WEB_SEARCH
    if search not in (SIMULATED_WEB_SEARCH, REAL_WEB_SEARCH):
        raise ConfigError(f"IRIS_WEB_SEARCH must be {SIMULATED_WEB_SEARCH} or {REAL_WEB_SEARCH}")

    ruled = pick("IRIS_RULED_TABLES") or ExtractMode.VISUAL
    if ruled not in (ExtractMode.VISUAL, ExtractMode.TEXT):
        raise ConfigError(f"IRIS_RULED_TABLES must be {ExtractMode.VISUAL} or {ExtractMode.TEXT}")

    def folder(name: str, default: Path) -> Path:
        raw = pick(name)
        try:
            return PROJECT_ROOT / default if raw is None else Path(raw).expanduser()
        except RuntimeError:
            raise ConfigError(f"{name} names the home of a user that does not exist") from None

    db = pick("IRIS_DB")
    try:
        db_path = PROJECT_ROOT / DEFAULT_DB if db is None else Path(db).expanduser()
    except RuntimeError:
        raise ConfigError("IRIS_DB names the home of a user that does not exist") from None

    return Settings(
        api_key=pick(API_KEY_VARIABLES.get(provider, "OPENAI_API_KEY")),
        model=pick("IRIS_MODEL", "model") or DEFAULT_MODELS.get(provider, DEFAULT_MODEL),
        identity_path=identity_path,
        identity_label=identity_label,
        provider=provider,
        max_turns=DEFAULT_MAX_TURNS if max_turns is None else max_turns,
        max_seconds=max_seconds,
        max_tokens=max_tokens,
        context_max_tokens=(
            _CONTEXT_DEFAULTS.max_tokens if context_max_tokens is None else context_max_tokens
        ),
        max_tool_result_tokens=(
            _CONTEXT_DEFAULTS.max_tool_result_tokens if result_tokens is None else result_tokens
        ),
        compact_threshold=compact_threshold,
        keep_recent=keep_recent,
        db_path=db_path,
        user=pick("IRIS_USER") or DEFAULT_OWNER,
        budget_max_tokens=limit("IRIS_BUDGET_MAX_TOKENS"),
        budget_max_cost=None if cost_raw is None else Decimal(cost_raw),
        prices=_read_prices(raw) if (raw := pick("IRIS_PRICES")) else {},
        embedding_key=pick("OPENAI_API_KEY"),
        embedding_model=pick("IRIS_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        retrieval_min_score=DEFAULT_MIN_SCORE if score_raw is None else float(score_raw),
        docs_path=folder("IRIS_DOCS", DEFAULT_DOCS),
        index_path=folder("IRIS_INDEX", DEFAULT_INDEX),
        files_path=folder("IRIS_FILES", DEFAULT_FILES),
        readings_path=folder("IRIS_READINGS", DEFAULT_READINGS),
        web_search=search,
        ruled_tables=ExtractMode(ruled),
        mode=pick("IRIS_MODE", "mode"),
        modes_path=MODES_FOLDER,
        skills_path=SKILLS_FOLDER,
    )


def context_policy(settings: Settings) -> ContextPolicy:
    """The context policy the settings describe."""
    return ContextPolicy(
        max_tokens=settings.context_max_tokens,
        compact_threshold=settings.compact_threshold,
        keep_recent=settings.keep_recent,
        max_tool_result_tokens=settings.max_tool_result_tokens,
    )


def require_api_key(settings: Settings) -> str:
    if settings.api_key is None:
        raise ConfigError(
            "OPENAI_API_KEY is not set: set it in the environment or in a .env file "
            "in the current directory (see .env.example)"
        )
    return settings.api_key
