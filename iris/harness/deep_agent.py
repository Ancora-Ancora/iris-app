"""The agent on the complete harness of the framework, deepagents, with its own parts off (ADR-0020).

What deepagents adds to the minimal harness is switched off by a profile, or never reaches the
model: the Tools offered are those of the registry, and a call to another is an unknown Tool.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from iris.harness.agent import Agent, agent_on  # first: it cleans the environment the framework reads

from deepagents import create_deep_agent
from deepagents.profiles import GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile
from langgraph.checkpoint.base import BaseCheckpointSaver

from iris.gates.approval import ApprovalGate
from iris.harness.budget import RunBudget
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider
from iris.harness.images import open_image
from iris.harness.turn_controller import TurnController
from iris.schemas.context import Images
from iris.schemas.run import Turn
from iris.skills import Skill, with_skills
from iris.tools import load_skill
from iris.tools.registry import ToolRegistry

# The name deepagents gives to the provider of `_Bridge`, from the name of its class. Were it wrong, the
# profile would not be found and no error would tell: the test on the summaries does.
_BRIDGE = "_bridge"

register_harness_profile(
    _BRIDGE,
    HarnessProfile(
        excluded_middleware=frozenset({
            "SummarizationMiddleware",
            "PatchToolCallsMiddleware",
            "AnthropicPromptCachingMiddleware",
            "UnsupportedContentMiddleware",
            "ModelRefusalMiddleware",
        }),
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    ),
)


def build_deep_agent(
    skills: Sequence[Skill],
    tools: ToolRegistry,
    identity: str,
    mcp: Sequence[Any],
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    provider: LLMProvider,
    gate: ApprovalGate,
    context: ContextManager | None = None,
    controller: TurnController | None = None,
    on_turn: Callable[[Turn], None] | None = None,
    budget: RunBudget | None = None,
    model: str = "",
    images: Images = open_image,
) -> Agent:
    """An Agent on the complete harness; `identity` is the system prompt, the rest is as in `build_agent`.

    With `skills`, those of a Mode, their names follow the identity and `load_skill` is added to
    `tools`, the registry the gate holds. They are refused with a `context`, which already holds its
    system prompt. `mcp`, the external servers, is refused until IRIS supports them.
    """
    if mcp:
        raise ValueError("external servers are not supported yet")
    if skills:
        if context is not None:
            raise ValueError("skills cannot be given with a context, whose system prompt is already made")
        identity = with_skills(identity, skills)
        tools.register(load_skill.SPEC, load_skill.make(skills))
    return agent_on(
        create_deep_agent, tools, identity, checkpointer,
        provider, gate, context, controller, on_turn, budget, model, images,
    )
