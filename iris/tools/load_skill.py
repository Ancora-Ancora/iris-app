"""load_skill: gives a Skill, or one of its resources, from what was read with the Mode."""

from collections.abc import Callable, Sequence

from iris.schemas.tools import RiskLevel, ToolError, ToolSpec
from iris.skills import Skill

NAME = "load_skill"

SPEC = ToolSpec(
    name=NAME,
    description=(
        "Loads a skill: without `resource` its instructions and the names of its resources, "
        "with `resource` that one resource."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "The name of the skill."},
            "resource": {"type": "string", "description": "The name of one of its resources."},
        },
        "required": ["name"],
        "additionalProperties": False,
    },
    risk=RiskLevel.READ_ONLY,
)


def make(skills: Sequence[Skill]) -> Callable[..., str]:
    # What the model writes is only ever a key of these dictionaries, never a path.
    known = {skill.name: skill for skill in skills}

    def load_skill(name: str, resource: str | None = None) -> str:
        skill = known.get(name)
        if skill is None:
            raise ToolError(f"no skill named {name}", f"skills: {', '.join(known) or 'none'}")
        names = ", ".join(skill.resources)
        if resource is None:
            if not names:
                return skill.instructions
            return f"{skill.instructions}\n\nResources of this skill, pass one as `resource`: {names}"
        if resource not in skill.resources:
            raise ToolError(f"skill {name} has no resource {resource}", f"resources: {names or 'none'}")
        return skill.resources[resource]

    return load_skill
