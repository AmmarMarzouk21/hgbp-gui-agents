from __future__ import annotations

from dataclasses import dataclass

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.planning.task_plan import TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIState


@dataclass(frozen=True)
class CompletionContext:
    task_instruction: str
    current_state: GUIState

    action_history: tuple[GUIAction, ...]
    observation_history: tuple[str, ...]

    plan: TaskPlan | None = None

    def recent_action_text(self, max_actions: int = 10) -> str:
        actions = self.action_history[-max_actions:]

        if not actions:
            return "No actions executed yet."

        return "\n".join(
            f"{index + 1}. {action.to_raw()}"
            for index, action in enumerate(actions)
        )

    def recent_observation_text(
        self,
        max_observations: int = 3,
        max_chars_per_observation: int = 1500,
    ) -> str:
        observations = self.observation_history[-max_observations:]

        if not observations:
            return "No previous observations available."

        chunks: list[str] = []

        for index, observation in enumerate(observations):
            chunks.append(
                f"Observation {index + 1}:\n"
                f"{observation[-max_chars_per_observation:]}"
            )

        return "\n\n".join(chunks)

    def plan_text(self) -> str:
        if self.plan is None or self.plan.is_empty():
            return "No plan available."

        return self.plan.as_text()