from __future__ import annotations

from dataclasses import dataclass, field

from online_dfs_agent.modules.state.gui_state import GUIState


@dataclass
class StateMemory:
    """
    Stores discovered GUI states.
    """

    states: dict[str, GUIState] = field(default_factory=dict)

    def reset(self) -> None:
        self.states.clear()

    def add(self, state: GUIState) -> GUIState:
        """
        Store a state.

        If the same state_id is reached multiple ways, keep the version
        with the shorter path because reset-and-replay will be cheaper.
        """
        existing_state = self.states.get(state.state_id)

        if existing_state is None:
            self.states[state.state_id] = state
            return state

        existing_depth = getattr(existing_state, "depth", 0)
        new_depth = getattr(state, "depth", 0)

        if new_depth < existing_depth:
            self.states[state.state_id] = state
            return state

        return existing_state

    def get(self, state_id: str) -> GUIState | None:
        return self.states.get(state_id)

    def get_required(self, state_id: str) -> GUIState:
        state = self.get(state_id)

        if state is None:
            raise KeyError(f"State not found in StateMemory: {state_id}")

        return state

    def has(self, state_id: str) -> bool:
        return state_id in self.states

    def num_states(self) -> int:
        return len(self.states)

    def all_state_ids(self) -> list[str]:
        return list(self.states.keys())

    def all_states(self) -> list[GUIState]:
        return list(self.states.values())