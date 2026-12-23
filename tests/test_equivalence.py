"""The suite gives today the outcomes it gave on the hand-written cycle, before the framework."""

import json
import re
from pathlib import Path

from iris.runtime import reports, verification

_INSTANT = re.compile(r'("created_at": ")[^"]*')  # when a memory was kept: never the same
RECORDED = Path(__file__).with_name("suite_before_framework.json")


def outcomes() -> dict:
    assert verification.main([]) == 0
    [(_, report)] = reports.latest(reports.REPORTS)
    return {
        attempt.case["id"]: {
            "passed": attempt.result.passed,
            "score": attempt.result.score,
            "stop_reason": attempt.run.stop_reason.value,
            "calls": [
                [[call.name, call.arguments, _INSTANT.sub(r"\1", result.content), result.error] for call, result in zip(turn.proposed_calls, turn.results, strict=True)]
                for turn in attempt.run.turns
            ],
            "answer": attempt.run.final_message,
            "tokens": [attempt.run.usage.input_tokens, attempt.run.usage.output_tokens],
        }
        for attempt in report.attempts
    }


def test_same_outcomes_as_the_hand_written_cycle(capsys):
    recorded, now = json.loads(RECORDED.read_text(encoding="utf-8")), outcomes()
    assert {name: now.get(name) for name in recorded} == recorded  # later cases never ran on that cycle
