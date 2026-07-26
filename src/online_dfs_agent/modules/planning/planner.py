from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field

from online_dfs_agent.modules.llm.llm_client import LLMClientProtocol, OpenAICompatibleLLMClient
from online_dfs_agent.modules.planning.task_plan import PlanStep, TaskPlan


@dataclass
class LLMPlanner:
    """
    High-level planner.

    Input:
        Main WebArena task instruction.
        Optional initial observation / URL.

    Output:
        Natural-language substeps.
    """

    llm_client: LLMClientProtocol = field(default_factory=OpenAICompatibleLLMClient)
    max_steps: int = 4
    temperature: float = 0.0
    max_tokens: int = 512
    max_observation_chars: int = 25000

    def plan(
        self,
        task_instruction: str,
        initial_observation: str | None = None,
        initial_url: str | None = None,
    ) -> TaskPlan:
        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(
                task_instruction=task_instruction,
                initial_observation=initial_observation,
                initial_url=initial_url,
            ),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        substeps = self._parse_substeps(response)
        substeps = substeps[: self.max_steps]

        steps = tuple(
            PlanStep(
                index=index + 1,
                description=substep,
            )
            for index, substep in enumerate(substeps)
        )

        return TaskPlan(
            task_instruction=task_instruction,
            steps=steps,
        )

    def _system_prompt(self) -> str:
        return (
            "You are the planner module of a GUI agent. "
            "Your job is to decompose the user task into high-level substeps. "
            "The substeps will be later used to guide suitable GUI actions. "
            "Substeps should be short, simple, and high-level. "
            "Substeps should describe the task in the simplest way, no complications needed. "
            "Include only steps directly required to satisfy the original task. "
            "Do not invent additional evidence sources or analyses that the user did not request. "
            "You may use the initial webpage observation to understand the website context, "
            "for example whether the agent starts on a login page, dashboard, product page, "
            "search page, or form page. "
            "Do not output browser actions. "
            "Do not output click/type/scroll commands. "
            "Do not mention element IDs. "
            "Return JSON only."
        )

    def _user_prompt(
        self,
        task_instruction: str,
        initial_observation: str | None,
        initial_url: str | None,
    ) -> str:
        observation_block = self._build_initial_observation_block(
            initial_observation=initial_observation,
            initial_url=initial_url,
        )

        return textwrap.dedent(
            f"""
            Task:
            {task_instruction}

            {observation_block}

            {PLANNER_PROMPT.format(MAX_STEPS=self.max_steps)}
            """
        ).strip()

    def _build_initial_observation_block(
        self,
        initial_observation: str | None,
        initial_url: str | None,
    ) -> str:
        parts: list[str] = []

        if initial_url:
            parts.append(f"Initial URL:\n{initial_url}")

        if initial_observation:
            compact_observation = self._compact_observation(initial_observation)
            parts.append(f"Initial webpage observation:\n{compact_observation}")

        if not parts:
            return "Initial webpage observation:\nNot provided."

        return "\n\n".join(parts)

    def _compact_observation(self, observation: str) -> str:
        observation = observation.strip()

        if len(observation) <= self.max_observation_chars:
            return observation

        return observation[: self.max_observation_chars] + "\n...[observation truncated]"

    def _parse_substeps(self, response: str) -> list[str]:
        data = self._parse_json(response)

        raw_substeps = data.get("substeps")

        if not isinstance(raw_substeps, list):
            raise ValueError(f"Planner response missing list field 'substeps': {response}")

        substeps: list[str] = []

        for item in raw_substeps:
            if not isinstance(item, str):
                continue

            item = item.strip()

            if item:
                substeps.append(item)

        return substeps

    def _parse_json(self, text: str) -> dict:
        text = text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)

            if not match:
                raise ValueError(f"Could not parse planner JSON response: {text}")

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise ValueError(f"Planner JSON response must be an object: {text}")

        return parsed


PLANNER_PROMPT = """
Return JSON only using this exact schema:
{{
  "substeps": [
    "substep 1",
    "substep 2"
  ]
}}

Rules:
- Maximum {MAX_STEPS} substeps.
- Use the initial webpage observation only to understand the starting context.
- Each substep should be short.
- Each substep should describe what needs to be achieved, not how to click it.
- Use as few steps as necessary, normally 2 to 4.
- Include only steps directly required to satisfy the original task.
- Substeps should describe the task in the simplest way, no complications needed.
- Do not invent additional evidence sources or analyses that the user did not request.
- Prefer the shortest plausible path to sufficient evidence.
- Do not output concrete GUI actions.
- Do not mention element IDs.
- Do not overcomplicate the substeps. 
- Make substeps simple, minimal and high-level.
- No markdown.
- No explanation.
"""