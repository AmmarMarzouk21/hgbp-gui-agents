from __future__ import annotations

from dataclasses import dataclass, field

from online_dfs_agent.modules.actions.action_generator_context import (
    ActionHistoryRecord,
)
from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIState


@dataclass
class ExecutionMemory:
    """
    Stores the current executed path of the agent.

    Raw actions are retained for modules that require GUIAction objects.
    Semantic action records are retained for action-generation prompts.
    """

    states: list[GUIState] = field(default_factory=list)
    actions: list[GUIAction] = field(default_factory=list)
    action_records: list[ActionHistoryRecord] = field(
        default_factory=list
    )

    def reset(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.action_records.clear()

    def add_state(
        self,
        state: GUIState,
    ) -> None:
        self.states.append(state)

    def add_action(
        self,
        action: GUIAction,
        record: ActionHistoryRecord,
    ) -> None:
        self.actions.append(action)
        self.action_records.append(record)

    def current_state(self) -> GUIState | None:
        if not self.states:
            return None

        return self.states[-1]

    def action_history(
        self,
    ) -> tuple[GUIAction, ...]:
        """
        Raw action history used by completion and other modules.
        """
        return tuple(self.actions)

    def semantic_action_history(
        self,
    ) -> tuple[ActionHistoryRecord, ...]:
        """
        Action history with target names and source-page information.
        """
        return tuple(self.action_records)

    def state_history(
        self,
    ) -> tuple[GUIState, ...]:
        return tuple(self.states)

    def observation_history(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            state.observation_text
            for state in self.states
        )

    def recent_actions(
        self,
        max_actions: int = 10,
    ) -> tuple[GUIAction, ...]:
        return tuple(
            self.actions[-max_actions:]
        )

    def recent_action_records(
        self,
        max_actions: int = 10,
    ) -> tuple[ActionHistoryRecord, ...]:
        return tuple(
            self.action_records[-max_actions:]
        )

    def recent_states(
        self,
        max_states: int = 3,
    ) -> tuple[GUIState, ...]:
        return tuple(
            self.states[-max_states:]
        )