from __future__ import annotations

from dataclasses import dataclass

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.memory.failure_memory import FailedPathRecord
from online_dfs_agent.modules.planning.task_plan import TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIState


@dataclass(frozen=True)
class ActionHistoryRecord:
    """
    Semantic snapshot of an action at the state where it was executed.

    Accessibility element IDs are meaningful only within their source
    observation, so the target role and name are stored immediately.
    """

    action: GUIAction
    source_title: str | None = None
    source_url: str | None = None
    target_role: str | None = None
    target_name: str | None = None

    @classmethod
    def capture(
        cls,
        action: GUIAction,
        state: GUIState,
    ) -> ActionHistoryRecord:
        target_role: str | None = None
        target_name: str | None = None

        if action.element_id is not None:
            try:
                element_id = int(action.element_id)
            except (TypeError, ValueError):
                element_id = None

            if element_id is not None:
                element = state.elements.get(element_id)

                if element is not None:
                    target_role = element.role.strip() or None
                    target_name = (
                        " ".join(element.name.split()).strip()
                        or None
                    )

        return cls(
            action=action,
            source_title=state.title,
            source_url=state.url,
            target_role=target_role,
            target_name=target_name,
        )

    def as_text(self) -> str:
        parts = [self.action.to_raw()]

        if self.target_role and self.target_name:
            parts.append(
                f"target={self.target_role} "
                f"'{self.target_name}'"
            )
        elif self.target_role:
            parts.append(
                f"target={self.target_role}"
            )
        elif self.action.element_id is None:
            parts.append("target=browser-level action")

        if self.source_title:
            parts.append(
                f"from page='{self.source_title}'"
            )

        return " | ".join(parts)


@dataclass(frozen=True)
class ActionGenerationContext:
    """
    Context for semantic action filtering.
    """

    task_instruction: str
    current_state: GUIState

    all_actions: tuple[GUIAction, ...] = ()
    action_history: tuple[ActionHistoryRecord, ...] = ()
    observation_history: tuple[str, ...] = ()
    plan: TaskPlan | None = None
    failed_paths: tuple[FailedPathRecord, ...] = ()

    def plan_text(self) -> str:
        if self.plan is None or self.plan.is_empty():
            return "No plan available."

        return self.plan.as_text()

    def recent_action_text(
        self,
        max_actions: int = 10,
    ) -> str:
        records = self.action_history[
            -max_actions:
        ]

        if not records:
            return "No actions on the current trajectory."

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
        max_chars_per_observation: int = 7000,
    ) -> str:
        observations = self.observation_history[
            -max_observations:
        ]

        if not observations:
            return "No previous observations available."

        chunks: list[str] = []

        for index, observation in enumerate(
            observations,
            start=1,
        ):
            chunks.append(
                f"Observation {index}:\n"
                f"{observation[:max_chars_per_observation]}"
            )
            if len(observation) > max_chars_per_observation:
                chunks.append(
                    "... (Rest of observation truncated due to length limit)"
                )

        return "\n\n".join(chunks)