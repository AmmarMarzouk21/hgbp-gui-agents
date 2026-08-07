from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from online_dfs_agent.modules.actions.gui_action import GUIAction

@dataclass
class GUIElement:
    element_id: int
    role: str
    name: str
    depth: int
    raw_line: str

    parent_id: int | None = None
    children_ids: tuple[int, ...] = ()
    
@dataclass
class GUIState:
    """
    Agent-side representation of the current GUI state.
    """

    state_id: str
    observation_text: str
    canonical_text: str

    url: str | None = None
    title: str | None = None

    # These are deterministic agent-facing IDs.
    element_ids: tuple[int, ...] = ()
    elements: dict[int, GUIElement] = field(default_factory=dict)

    # agent ID -> current Chromium/WebArena ID
    browser_id_by_agent_id: dict[int, int] = field(
        default_factory=dict
    )

    path_actions: tuple[GUIAction, ...] = ()
    depth: int = 0
    
    # Exact state from which each path action was originally executed.
    path_source_states: tuple["GUIState", ...] = field(
        default_factory=tuple,
        repr=False,
    )

    raw_observation: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)