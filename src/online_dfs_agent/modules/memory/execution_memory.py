from __future__ import annotations

from dataclasses import dataclass, field

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIState


@dataclass
class ExecutionMemory:
    """
    Stores the current executed path of the agent.
    """

    states: list[GUIState] = field(default_factory=list)
    actions: list[GUIAction] = field(default_factory=list)

    def reset(self) -> None:
        self.states.clear()
        self.actions.clear()

    def add_state(self, state: GUIState) -> None:
        self.states.append(state)

    def add_action(self, action: GUIAction) -> None:
        self.actions.append(action)

    def current_state(self) -> GUIState | None:
        if not self.states:
            return None

        return self.states[-1]

    def action_history(self) -> tuple[GUIAction, ...]:
        return tuple(self.actions)

    def state_history(self) -> tuple[GUIState, ...]:
        return tuple(self.states)

    def observation_history(self) -> tuple[str, ...]:
        return tuple(state.observation_text for state in self.states)

    def recent_actions(self, max_actions: int = 10) -> tuple[GUIAction, ...]:
        return tuple(self.actions[-max_actions:])

    def recent_states(self, max_states: int = 3) -> tuple[GUIState, ...]:
        return tuple(self.states[-max_states:])