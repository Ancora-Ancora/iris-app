"""Sample Conversation of 30 exchanges with a scripted model, for the demo, the tests and the Live run.

Invented, everyday content. The simulated summary only follows a marker (`Fact: `) and a length
limit: it does not know which facts the tests check, so what a policy loses depends on when it
compacts, and is the same every time.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from iris.gates.approval import ApprovalGate
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider
from iris.harness.loop import AgentLoop
from iris.harness.scripted import FakeClock, answer
from iris.harness.tokens import estimate, message_tokens
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.context import ContextMeasures, ContextPolicy, Message
from iris.schemas.llm import LLMResponse, Usage
from iris.tools import build_registry

SYSTEM = "You are IRIS, a personal assistant. Answer briefly."
MARKER = "Fact: "
# Length limit of the simulated summary. It is what makes the policies differ: at 470 characters
# the summary holds the newest facts and the three the questions need survive in "on", while in
# "on, aggressive" (compacting later, with four long facts at the end) the oldest, the locker
# code, is cut. Limits from about 450 to 500 give the same result; re-check the tests if it moves.
MAX_SUMMARY_CHARS = 470
START = datetime(2026, 12, 18, 8, 30, tzinfo=timezone(timedelta(hours=1)))
STEP = timedelta(minutes=9)  # between the starts of two requests

FACTS = ("4817", "14 March", "Ferraro")


@dataclass(frozen=True)
class Exchange:
    request: str
    answer: str
    protected: bool = False


EXCHANGES: tuple[Exchange, ...] = (
    Exchange(
        "From now on keep every answer to two sentences at most, and call me Giulia.",
        "Understood, Giulia: two sentences at most.",
        protected=True,
    ),
    Exchange("Good morning. What is a quick breakfast with eggs?", "Scrambled eggs on toast, ready in five minutes."),
    Exchange("Nice. Fact: the bakery on the corner opens at seven.", "Good to know, the bakery opens at seven."),
    Exchange(
        "Fact: the gym locker code is 4817. I always forget it.",
        "Noted: the gym locker code is on record.",
    ),
    Exchange("How long should I run today?", "Thirty easy minutes is plenty for a weekday."),
    Exchange("Fact: the train to the office leaves at 8:12. Is that tight?", "It is tight but doable if you leave by 7:50."),
    Exchange("Suggest a playlist for the commute.", "Try something calm: soft piano or an acoustic mix."),
    Exchange("Fact: the weekly team meeting is on Tuesdays. Any prep tips?", "Write three bullet points of your updates beforehand."),
    Exchange("Convert 20 degrees Celsius to Fahrenheit.", "Twenty degrees Celsius is 68 degrees Fahrenheit."),
    Exchange("Fact: Marta prefers tea to coffee. What can I bring her?", "A box of jasmine tea would be a nice gift."),
    Exchange("Give me a synonym for important.", "Significant, or crucial if you want more weight."),
    Exchange("Fact: the printer on the second floor is out of toner. Who fixes that?", "Ask the front desk: they order the toner."),
    Exchange(
        "Fact: the dentist appointment is on 14 March. Should I book the day off?",
        "A morning off should be enough for a check-up.",
    ),
    Exchange("What is a polite way to decline an invitation?", "Thank them warmly and say your calendar is full."),
    Exchange("Fact: the office closes early on Friday. Plan around it.", "Understood, Friday means an early finish."),
    Exchange("Is it better to walk or take the bus for two kilometres?", "Walk if the weather is fine: it takes about 25 minutes."),
    Exchange("Fact: Luca's birthday is in April. A gift idea?", "A good book or a small plant usually works."),
    Exchange("How do I remove a coffee stain from a shirt?", "Rinse with cold water, then dab with a little soap."),
    Exchange("Fact: the landlord visits on the first of the month. Remind me then.", "I will keep the first of the month in mind."),
    Exchange("What is a healthy afternoon snack?", "A handful of almonds and an apple are a good pair."),
    Exchange("Fact: the library is closed on Mondays. Any other quiet places?", "A small cafe or the park near you may do."),
    Exchange("Translate good evening into Spanish.", "Buenas noches is used after dark, buenas tardes before."),
    Exchange(
        "Fact: the plumber is called Mr Ferraro. He comes tomorrow at ten.",
        "Noted, the plumber is expected tomorrow at ten.",
    ),
    Exchange("How much water should I drink in a day?", "About two litres, a little more if you exercise."),
    Exchange("Fact: the neighbours from the third floor are away until Sunday. Water their plants?", "A short watering every other day will do."),
    Exchange("Fact: the quarterly report is due to the finance director on the twentieth. A good title?", "Quarterly Review: Results and Next Steps is clear and short."),
    Exchange("Fact: the new cinema near the station opens next week. Suggest a plan.", "Pick a weekday evening: it will be quieter."),
    Exchange("Fact: the pharmacy by the river stays open late on Thursdays. Give me a short stretch routine.", "Neck rolls, hamstring stretch and a slow forward fold."),
    Exchange("What time should I go to bed to wake up at six?", "Around ten in the evening gives you eight hours."),
    Exchange(
        "Before bed, remind me of the three practical details I told you about: the code, the date and the name.",
        "",
    ),
)


class SampleProvider(LLMProvider):
    """Answers each request of the Conversation in order; the last reports the facts it can see."""

    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> LLMResponse:
        self.requests.append(copy.deepcopy(messages))
        position = len(self.requests) - 1
        if position < len(EXCHANGES) - 1:
            return answer(EXCHANGES[position].answer)
        seen = "\n".join(str(m.get("content", "")) for m in messages[:-1])
        found = [fact for fact in FACTS if fact in seen]
        text = "I can find: " + ", ".join(found) + "." if found else "I cannot find any of them."
        return answer(text)


_BLOCK = re.compile(r"^--- \w+ ---\n", re.MULTILINE)
_SENTENCE = re.compile(re.escape(MARKER) + r"[^.\n]*\.")


def simulated_summary(messages: list[dict]) -> LLMResponse:
    """The sentences marked as facts, newest first, up to a fixed length; those of an earlier summary included.

    Reports an estimated usage: the tokens of the request it gets and of its answer.
    """
    chronological: list[str] = []
    for message in messages:
        if message["role"] == "system":
            continue
        for block in _BLOCK.split(str(message["content"])):
            sentences = _SENTENCE.findall(block)
            if block.startswith("[summary of"):
                sentences.reverse()  # a summary lists its facts newest first
            chronological.extend(sentences)
    chosen: list[str] = []
    size = 0
    for sentence in reversed(chronological):
        if sentence in chosen:
            continue
        size += len(sentence) + 1
        if size > MAX_SUMMARY_CHARS:
            break
        chosen.append(sentence)
    text = "\n".join(chosen)
    request = sum(message_tokens(Message(m["role"], str(m["content"]))) for m in messages)
    return answer(text, Usage(request, estimate(text)))


@dataclass(frozen=True)
class SampleResult:
    measures: ContextMeasures
    requests: list[list[dict[str, Any]]]  # as the provider got them, one per exchange
    summary_requests: list[list[dict[str, Any]]]
    kept: int  # how many facts the last answer reports
    archive: ContextArchive
    answer: str


SAMPLE_POLICIES: tuple[tuple[str, ContextPolicy], ...] = (
    ("off", ContextPolicy(compact_threshold=1)),
    ("on", ContextPolicy(max_tokens=2400, compact_threshold=0.8, keep_recent=6)),
    ("on, aggressive", ContextPolicy(max_tokens=2400, compact_threshold=0.7, keep_recent=2)),
)


def run_sample(policy: ContextPolicy) -> SampleResult:
    """The 30 exchanges through a real loop, one Conversation, one request each."""
    store = Store()
    archive = ContextArchive(policy.max_tool_result_tokens)
    registry = build_registry(store, archive)
    provider = SampleProvider()
    summary_requests: list[list[dict[str, Any]]] = []

    def complete(messages: list[dict]) -> LLMResponse:
        summary_requests.append(copy.deepcopy(messages))
        return simulated_summary(messages)

    context = ContextManager(SYSTEM, policy, archive, complete=complete, risk=registry.risk)
    loop = AgentLoop(
        provider, registry, ApprovalGate(registry, lambda description: True), context,
        controller=TurnController(clock=FakeClock(START, STEP)),
    )
    final = ""
    for exchange in EXCHANGES:
        run = loop.run(exchange.request)
        context.keep(run, protected=exchange.protected)
        final = run.final_message or ""
    kept = sum(fact in final for fact in FACTS)
    return SampleResult(context.measures, provider.requests, summary_requests, kept, archive, final)
