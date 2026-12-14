"""Which providers the live tests can run against, decided from credentials."""

from collections.abc import Mapping
from pathlib import Path

from iris.config import parse_env_file

PROVIDERS = ("openai", "anthropic")

_KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}
# Read by the vendor library from the process environment only: `.env` never
# reaches it, so a value there does not count.
_ENVIRONMENT_ONLY_KEYS = {"anthropic": ("ANTHROPIC_AUTH_TOKEN",)}


def has_credentials(
    provider: str, environ: Mapping[str, str], env_file: Path, home: Path
) -> bool:
    keys = _KEYS.get(provider)
    if keys is None:
        return False
    file_values = parse_env_file(env_file)
    if any(environ.get(key) or file_values.get(key) for key in keys):
        return True
    if any(environ.get(key) for key in _ENVIRONMENT_ONLY_KEYS.get(provider, ())):
        return True
    # Existence only: the profile directory is never listed or read.
    return provider == "anthropic" and (home / ".config" / "anthropic").is_dir()
