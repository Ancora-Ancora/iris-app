"""Live run of the visual Reading. It costs two requests with an image each.

Run with `python -m pytest -m live tests/live/test_live_reading.py -s`. Outcomes go to docs/live-runs.md.
"""

import json
import os
import re
from pathlib import Path

import pytest

from iris.config import DEFAULT_MODELS, load_settings
from iris.harness.gateway import create_provider
from iris.harness.images import open_image
from iris.harness.multimodal import INSTRUCTION, extract, media_ref
from iris.harness.tokens import estimate, image_tokens
from tests.draw_fixtures import MEDIA
from tests.live.credentials import PROVIDERS, has_credentials

pytestmark = pytest.mark.live

EXPECTED = json.loads((MEDIA / "expected.json").read_text(encoding="utf-8"))


def _read(name, provider, model):
    """The transcription, with the tokens charged beside those estimated."""
    path = MEDIA / name
    result = extract(media_ref(path), provider=provider, model=model)
    picture = open_image(str(path))
    about = estimate(INSTRUCTION) + image_tokens(picture.width, picture.height)
    cost = result.cost_hint
    print(f"\n{model}, {name}: {cost.input_tokens} tokens in (estimated {about}), {cost.output_tokens} out, {cost.seconds} s")
    print(result.content)
    return result.content


@pytest.mark.parametrize("name", PROVIDERS)
def test_a_note_and_a_table(name, monkeypatch):
    if not has_credentials(name, os.environ, Path(".env"), Path.home()):
        pytest.skip(f"no credentials for {name}")
    monkeypatch.setenv("IRIS_PROVIDER", name)
    settings = load_settings({"model": DEFAULT_MODELS[name]})
    provider = create_provider(settings)

    notes = _read("appunti.png", provider, settings.model)
    tasks = [task for task in EXPECTED["tasks"] if task.lower() in notes.lower()]
    print(f"tasks right: {len(tasks)} of {len(EXPECTED['appunti.png'])}")

    table = _read("tabella.png", provider, settings.model)
    lines = [[cell.strip(" *") for cell in line.strip().strip("|").split("|")] for line in table.splitlines()]
    rows = {line[0]: [re.sub(r"\D", "", cell) for cell in line[1:]] for line in lines if line[0] in EXPECTED["rows"]}
    right = sum(a == str(b) for area, values in EXPECTED["rows"].items() for a, b in zip(rows.get(area, []), values))
    wanted = sum(map(len, EXPECTED["rows"].values()))
    print(f"values right: {right} of {wanted}")
    assert tasks == EXPECTED["tasks"] and right == wanted
