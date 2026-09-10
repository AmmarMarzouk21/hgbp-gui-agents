from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from online_dfs_agent.modules.actions.action_generator_context import (
    ActionHistoryRecord,
)
from online_dfs_agent.modules.planning.task_plan import TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIState

if TYPE_CHECKING:
    from online_dfs_agent.modules.completion.completion_detector import CompletionResult



@dataclass(frozen=True)
class CompletionContext:
    task_instruction: str
    current_state: GUIState

    action_history: tuple[ActionHistoryRecord, ...]
    observation_history: tuple[str, ...]
    
    last_completion_result: CompletionResult | None = None

    plan: TaskPlan | None = None

    def recent_action_text(
        self,
        max_actions: int = 5,
    ) -> str:
        records = self.action_history[-max_actions:]

        if not records:
            return "No actions executed yet."

        return "\n".join(
            f"{index}. {record.as_text()}"
            for index, record in enumerate(
                records,
                start=1,
            )
        )

    def recent_observation_text(
        self,
        max_observations: int = 2,
        max_chars_per_observation: int = 25000,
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
    
    def last_completion_result_text(self) -> str:
        if self.last_completion_result is None:
            return "No previous completion result available."

        return (
            f"(Is Complete: {self.last_completion_result.is_complete}\n"
            f"Confidence: {self.last_completion_result.completion_confidence}\n"
            f"Reason: {self.last_completion_result.reason}\n"
            f"Final Answer: {self.last_completion_result.final_answer})"
        )