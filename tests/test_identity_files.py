from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOUL = (ROOT / "SOUL.md").read_text(encoding="utf-8")
FIXTURES = ROOT / "tests" / "fixtures"


def test_soul_has_the_five_sections():
    headings = [
        "## Who you are",
        "## Tone",
        "## Rules",
        "## Boundaries",
        "## What you cannot do yet",
    ]
    positions = [SOUL.find(h) for h in headings]
    assert all(p >= 0 for p in positions)
    assert positions == sorted(positions)


def test_soul_tells_iris_to_reply_in_italian():
    assert "Reply in Italian unless asked otherwise." in SOUL


def test_soul_states_current_limits():
    section = SOUL.split("## What you cannot do yet", 1)[1].lower()
    for word in ("memory", "tools", "actions"):
        assert word in section


def test_fixture_a_declares_personale():
    text = (FIXTURES / "identity_a.md").read_text(encoding="utf-8")
    assert "PERSONALE" in text and "UFFICIO" not in text


def test_fixture_b_declares_ufficio():
    text = (FIXTURES / "identity_b.md").read_text(encoding="utf-8")
    assert "UFFICIO" in text and "PERSONALE" not in text
