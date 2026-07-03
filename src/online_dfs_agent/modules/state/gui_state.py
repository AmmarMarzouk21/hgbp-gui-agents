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
    element_ids: tuple[int, ...] = ()
    elements: dict[int, GUIElement] = field(default_factory=dict)
    
    path_actions: tuple[GUIAction, ...] = ()
    depth: int = 0
    
    raw_observation: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)