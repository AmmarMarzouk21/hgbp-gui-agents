from __future__ import annotations

import re
from dataclasses import dataclass

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIState
from online_dfs_agent.utils.constants import SPECIAL_KEYS, TYPING_MAX_LENGTH, MAX_PAGE_NUMBER


@dataclass
class ValidActions:
    """
    Generates all syntactically valid WebArena ID-based actions that can be
    constructed from the current GUIState.
    """

    dummy_text: str = "dummy"
    dummy_stop_answer: str = "done"

    include_click: bool = True
    include_hover: bool = False
    include_type: bool = True

    include_scroll: bool = False
    include_press: bool = False

    include_new_tab: bool = False
    include_close_tab: bool = False
    include_tab_focus: bool = False

    include_go_back: bool = False
    include_go_forward: bool = False
    include_goto_current_url: bool = False

    include_stop: bool = True

    scroll_directions: tuple[str, ...] = ("down", "up")
    type_enter_flags: tuple[int, ...] = (0, 1)

    def get_available_actions(self, state: GUIState) -> list[GUIAction]:
        raw_actions: list[str] = []

        raw_actions.extend(self._element_actions(state))
        raw_actions.extend(self._global_actions(state))

        return self._to_gui_actions(raw_actions)

    def _element_actions(self, state: GUIState) -> list[str]:
        raw_actions: list[str] = []

        text = self.dummy_text[:TYPING_MAX_LENGTH]

        for element_id in state.element_ids:
            if self.include_click:
                raw_actions.append(f"click [{element_id}]")

            if self.include_hover:
                raw_actions.append(f"hover [{element_id}]")

            if self.include_type:
                for enter_flag in self.type_enter_flags:
                    raw_actions.append(f"type [{element_id}] [{text}] [{enter_flag}]")

        return raw_actions

    def _global_actions(self, state: GUIState) -> list[str]:
        raw_actions: list[str] = []

        if self.include_scroll:
            for direction in self.scroll_directions:
                raw_actions.append(f"scroll [{direction}]")

        if self.include_press:
            for key in SPECIAL_KEYS:
                raw_actions.append(f"press [{key}]")

        if self.include_new_tab:
            raw_actions.append("new_tab")

        if self.include_close_tab:
            # WebArena parser uses close_tab.
            raw_actions.append("close_tab")

        if self.include_tab_focus:
            for tab_index in self._extract_tab_indices(state):
                raw_actions.append(f"tab_focus [{tab_index}]")

        if self.include_go_back:
            raw_actions.append("go_back")

        if self.include_go_forward:
            raw_actions.append("go_forward")

        if self.include_goto_current_url and state.url:
            raw_actions.append(f"goto [{state.url}]")

        if self.include_stop:
            raw_actions.append(f"stop [{self.dummy_stop_answer}]")

        return raw_actions

    def _extract_tab_indices(self, state: GUIState) -> list[int]:
        tab_indices: list[int] = []

        for match in re.finditer(r"Tab\s+(\d+)", state.observation_text):
            tab_indices.append(int(match.group(1)))

        if not tab_indices:
            tab_indices.append(0)

        # Deduplicate only. No semantic validation.
        return sorted(set(tab_indices))[:MAX_PAGE_NUMBER]

    def _to_gui_actions(self, raw_actions: list[str]) -> list[GUIAction]:
        actions: list[GUIAction] = []
        seen: set[str] = set()

        for raw_action in raw_actions:
            if raw_action in seen:
                continue

            actions.append(GUIAction.from_raw(raw_action))
            seen.add(raw_action)

        return actions