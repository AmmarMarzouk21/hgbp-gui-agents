from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from online_dfs_agent.modules.llm.llm_client import LLMClientProtocol, OpenAICompatibleLLMClient
from online_dfs_agent.modules.planning.task_plan import PlanStep, TaskPlan


@dataclass
class LLMPlanner:
    """
    High-level planner.

    Input:
        Main WebArena task instruction.

    Output:
        Natural-language substeps.
    """

    llm_client: LLMClientProtocol = field(default_factory=OpenAICompatibleLLMClient)
    max_steps: int = 8
    temperature: float = 0.0
    max_tokens: int = 512

    def plan(self, task_instruction: str) -> TaskPlan:
        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(task_instruction),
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
            "Do not output browser actions. "
            "Do not output click/type/scroll commands. "
            "Do not mention element IDs. "
            "Return JSON only."
        )

    def _user_prompt(self, task_instruction: str) -> str:
        return f"""
                Task:
                {task_instruction}

                Return JSON only using this exact schema:
                {{
                "substeps": [
                    "substep 1",
                    "substep 2"
                ]
                }}

                Rules:
                - Maximum {self.max_steps} substeps.
                - Each substep should be short.
                - Each substep should describe what needs to be achieved, not how to click it.
                - Do not overcomplicate the substeps. Keep them simple and high-level.
                - No markdown.
                - No explanation.
                """.strip()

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