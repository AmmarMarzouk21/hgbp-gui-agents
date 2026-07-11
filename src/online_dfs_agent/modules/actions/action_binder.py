from __future__ import annotations

import re

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIState


def bind_action_to_browser(
    action: GUIAction,
    state: GUIState,
) -> GUIAction:
    """
    Convert an agent-facing action into a WebArena action using the
    Chromium ID valid in the current observation.
    """

    if action.element_id is None:
        return action

    agent_id = int(action.element_id)

    browser_id = state.browser_id_by_agent_id.get(agent_id)

    if browser_id is None:
        raise ValueError(
            f"Agent element ID {agent_id} does not exist in "
            f"current state {state.state_id}"
        )

    browser_raw = re.sub(
        r"^([a-z_]+\s+\[)\d+(\])",
        rf"\g<1>{browser_id}\2",
        action.to_raw(),
        count=1,
    )

    if browser_raw == action.to_raw():
        raise ValueError(
            f"Could not bind element action: {action.to_raw()}"
        )

    return GUIAction.from_raw(browser_raw)