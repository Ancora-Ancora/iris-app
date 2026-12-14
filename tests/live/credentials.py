"""Which providers the live tests can run against, decided from credentials."""

from collections.abc import Mapping
from pathlib import Path

from iris.config import parse_env_file

PROVIDERS = ("openai", "anthropic")

_KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
}


def has_credentials(
    provider: str, environ: Mapping[str, str], env_file: Path, home: Path
) -> bool:
    keys = _KEYS.get(provider)
    if keys is None:
        return False
    file_values = parse_env_file(env_file)
    if any(environ.get(key) or file_values.get(key) for key in keys):
        return True
    # Existence only: the profile directory is never listed or read.
    return provider == "anthropic" and (home / ".config" / "anthropic").is_dir()
