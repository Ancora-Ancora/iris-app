"""The view Valutazioni: the reports of the suite, read only."""

import pytest
from fastapi.testclient import TestClient

from iris.runtime import reports, verification
from iris.web.server import create_app
from tests.test_suite_command import folder
from tests.test_web_runs import HERE, opened


@pytest.fixture
def client():
    return TestClient(create_app(opened(), 8700), base_url=HERE, headers={"origin": HERE})


SHORT = [f"Modello simulato, 525 token, {time}" for time in ("meno di 1 s", "1 s", "2 s")]  # the real clock


def listed(client):
    return client.get("/api/conversation").json()["reports"]


def test_no_report(client):
    assert listed(client) == []


def test_reports_newest_first(client, tmp_path, capsys):
    verification.main([])
    verification.main(folder(tmp_path, expectations={"contains": ["z"], "max_turns": 3}, kind="both"))
    last, first = listed(client)
    assert first["title"] == "13 casi superati su 13" and last["title"] == "0 casi superati su 1"
    assert first["more"] in SHORT and "202" in first["when"]
    [seen] = client.get(f"/api/reports/{last['id']}").json()["cases"]
    assert seen["title"] == "a"
    assert seen["outcome"] == "Non superato, punteggio 0,50: risultato non superato, percorso superato"
    assert seen["notes"] == ["contains: not in the answer: 'z'"]
    every = client.get(f"/api/reports/{first['id']}").json()["cases"]
    assert [c["outcome"] for c in every][:2] == ["Superato, punteggio 1,00: risultato superato, percorso superato"] * 2 and every[1]["title"] == "02-memoria-tra-conversazioni"


def test_live_and_interrupted(client):
    from tests.test_evaluation import report

    reports.write(report(model="gpt-x").model_copy(update={"complete": False, "total": 1, "passed": 1}), reports.REPORTS)
    [one] = listed(client)
    assert one["title"] == "1 caso superato su 1, prova interrotta" and one["more"].startswith("Modello gpt-x")


def test_a_report_that_cannot_be_read_hides_no_other(client, capsys):
    verification.main([])
    (reports.REPORTS / "99999999-rotto.json").write_text("{}")
    assert len(listed(client)) == 1


def test_twenty_at_most(client):
    from tests.test_evaluation import report

    for _ in range(21):
        reports.write(report(), reports.REPORTS)
    assert len(listed(client)) == 20


@pytest.mark.parametrize("name", ["niente", "..%2Fpyproject", "%2e%2e"])
def test_report_not_there(client, name):
    assert client.get(f"/api/reports/{name}").status_code == 404


def test_right_result_by_the_wrong_path(client, tmp_path, capsys):
    verification.main(folder(tmp_path, expectations={"contains": ["y"], "tools_used": ["recall"]}, kind="both"))
    [seen] = client.get(f"/api/reports/{listed(client)[0]['id']}").json()["cases"]
    assert seen["outcome"] == "Non superato, punteggio 0,50: risultato superato, percorso non superato"
    assert "recall" in seen["notes"][0]


def test_the_page_says_how_to_run_the_suite(client):
    assert "<code>python -m iris.runtime.verification</code>" in client.get("/").text
