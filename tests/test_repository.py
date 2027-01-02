import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _active_lines(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_env_is_git_ignored():
    result = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT)
    assert result.returncode == 0


def test_env_example_holds_only_placeholders():
    example = ROOT / ".env.example"
    assert example.exists()
    lines = _active_lines(example)
    assert "OPENAI_API_KEY=your-openai-api-key" in lines
    secret = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
    assert not any(secret.search(line) for line in lines)


def test_env_example_keeps_identity_commented():
    example = ROOT / ".env.example"
    assert example.exists()
    assert not any(line.startswith("IRIS_IDENTITY=") for line in _active_lines(example))


def test_env_example_keeps_model_and_provider_commented():
    example = ROOT / ".env.example"
    assert example.exists()
    prefixes = ("IRIS_MODEL=", "IRIS_PROVIDER=", "ANTHROPIC_API_KEY=")
    assert not any(line.startswith(prefixes) for line in _active_lines(example))
    text = example.read_text()
    assert "ANTHROPIC_API_KEY" in text
    assert "ant auth login" in text


def test_commands_of_the_loop_name_no_vendor():
    for name in ("agent_hello.py", "chat.py", "web/__main__.py"):
        source = (ROOT / "iris" / name).read_text(encoding="utf-8")
        assert re.findall(r"(?i)openai|anthropic|claude", source) == [], name


def test_the_folder_of_the_files_is_said_to_hold_the_created_documents():
    example = " ".join((ROOT / ".env.example").read_text(encoding="utf-8").replace("\n# ", " ").split())
    assert "The files IRIS reads and writes, among them the Attachments and the Created documents" in example
    guide = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    # The folder holds more than what IRIS creates, and both guides say so.
    assert (
        "the files IRIS reads and writes, among them the Attachments and the Created documents, "
        "and the pages transcribed" in guide
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "where the files you attach and, in `lavoro/`, the files IRIS reads and writes, "
        "the documents it creates among them, are kept" in readme
    )


def test_file_is_said_to_list_the_whole_folder():
    """Also what the person puts there, not only what IRIS writes."""
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "`File` lists the files of the folder where IRIS writes, yours too" in readme
