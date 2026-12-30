"""The way in to a Run: one request of the person, pursued on a harness of the framework.

The complete one, but where the minimal one is asked for, to compare the two.
"""

from collections.abc import Callable

from iris.gates.approval import ApprovalGate
from iris.harness.budget import RunBudget
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider
from iris.harness.images import open_image
from iris.harness.turn_controller import TurnController
from iris.schemas.context import Images, Message
from iris.schemas.media import Content
from iris.schemas.run import AgentRun, Turn
from iris.tools.registry import ToolRegistry


class AgentLoop:
    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        gate: ApprovalGate,
        context: ContextManager,
        *,
        controller: TurnController | None = None,
        on_turn: Callable[[Turn], None] | None = None,
        budget: RunBudget | None = None,
        model: str = "",
        images: Images = open_image,
        minimal: bool = False,
    ) -> None:
        """`budget` is charged with each request, at the price of `model`; it may be replaced
        between two Runs, since one that is used up never opens again. `images` gives the copy to send of an image."""
        self._provider = provider
        self._registry = registry
        self._gate = gate
        self._context = context
        self._controller = controller or TurnController()
        self._on_turn = on_turn
        self.budget = budget
        self._model = model
        self._images = images
        self._minimal = minimal

    def run(self, user_message: Content) -> AgentRun:
        given = {
            "provider": self._provider,
            "gate": self._gate,
            "context": self._context,
            "controller": self._controller,
            "on_turn": self._on_turn,
            "budget": self.budget,
            "model": self._model,
            "images": self._images,
        }
        # Imported here: the framework is slow to import. The system prompt is empty: the Context holds it.
        if self._minimal:
            from iris.harness.agent import build_agent

            agent = build_agent(self._registry, "", **given)
        else:
            from iris.harness.deep_agent import build_deep_agent

            agent = build_deep_agent([], self._registry, "", [], **given)
        return agent.invoke([Message("user", user_message)])
