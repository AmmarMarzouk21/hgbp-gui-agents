from __future__ import annotations

from online_dfs_agent.modules.state.gui_state import GUIState

class ReplayError(RuntimeError):
    """
    Raised when reset-and-replay backtracking cannot reconstruct
    the requested target state.
    """

    def __init__(
        self,
        message: str,
        *,
        state: GUIState,
        reset_performed: bool,
        replayed_action_count: int,
    ) -> None:
        super().__init__(message)

        self.state = state
        self.reset_performed = reset_performed
        self.replayed_action_count = replayed_action_count