from __future__ import annotations
from dataclasses import dataclass

from online_dfs_agent.modules.actions.gui_action import ActionTypes, GUIAction
from online_dfs_agent.modules.memory.failure_memory import FailedPathRecord
from online_dfs_agent.modules.planning.task_plan import TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState


@dataclass(frozen=True)
class ActionGenerationContext:
    """
    Context for semantic action filtering.
    """

    task_instruction: str
    current_state: GUIState

    all_actions: tuple[GUIAction, ...] = ()
    action_history: tuple[GUIAction, ...] = ()
    observation_history: tuple[str, ...] = ()
    plan: TaskPlan | None = None
    failed_paths: tuple[FailedPathRecord, ...] = ()

    def plan_text(self) -> str:
        if self.plan is None or self.plan.is_empty():
            return "No plan available."

        return self.plan.as_text()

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
        max_observations: int = 2,
        max_chars_per_observation: int = 1200,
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