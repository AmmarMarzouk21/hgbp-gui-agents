from __future__ import annotations

import re
from dataclasses import dataclass

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState
from online_dfs_agent.utils.constants import (
    MAX_PAGE_NUMBER,
    SPECIAL_KEYS,
    TYPING_MAX_LENGTH,
)


@dataclass
class ValidActions:
    """
    Generates mechanically valid WebArena ID-based actions from the current GUIState.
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

    # If a textbox already exposes a StaticText child value, do not generate
    # another type action for it.
    skip_filled_text_inputs: bool = True

    scroll_directions: tuple[str, ...] = ("down", "up")

    # [1] means type + press Enter. For now this is dangerous because it can
    # submit forms too early, e.g. typing username then pressing Enter.
    type_enter_flags: tuple[int, ...] = (0,)

    def get_available_actions(self, state: GUIState) -> list[GUIAction]:
        raw_actions: list[str] = []

        raw_actions.extend(self._element_actions(state))
        raw_actions.extend(self._global_actions(state))

        return self._to_gui_actions(raw_actions)

    def _element_actions(self, state: GUIState) -> list[str]:
        raw_actions: list[str] = []
        text = self.dummy_text[:TYPING_MAX_LENGTH]

        for element_id in state.element_ids:
            element = state.elements.get(element_id)

            if element is None:
                continue

            if self.include_click and self._is_clickable_element(element, state):
                raw_actions.append(f"click [{element_id}]")

            if self.include_hover and self._is_hoverable_element(element, state):
                raw_actions.append(f"hover [{element_id}]")

            if self.include_type and self._is_typeable_element(element, state):
                for enter_flag in self.type_enter_flags:
                    raw_actions.append(
                        f"type [{element_id}] [{text}] [{enter_flag}]"
                    )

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

    def _is_clickable_element(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        role = element.role.lower()

        if role in {
            "button",
            "link",
            "checkbox",
            "radio",
            "combobox",
            "menuitem",
            "menuitemcheckbox",
            "menuitemradio",
            "option",
            "tab",
            "treeitem",
            "switch",
            "slider",
            "spinbutton",
        }:
            return True

        # Text inputs are clickable/focusable.
        if role in {"textbox", "searchbox"}:
            return True

        # WebArena/Chrome accessibility tree may expose images or text inside
        # clickable parents. Keep them only if the parent is clickable.
        if role in {"img", "statictext"}:
            return self._has_clickable_parent(element, state)

        return False

    def _is_hoverable_element(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        role = element.role.lower()

        if role in {
            "button",
            "link",
            "menuitem",
            "menuitemcheckbox",
            "menuitemradio",
            "option",
            "tab",
            "treeitem",
        }:
            return True

        if role in {"img", "statictext"}:
            return self._has_clickable_parent(element, state)

        return False

    def _is_typeable_element(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        role = element.role.lower()

        if role not in {
            "textbox",
            "searchbox",
            "combobox",
            "spinbutton",
        }:
            return False

        if self.skip_filled_text_inputs and self._text_input_has_value(element, state):
            return False

        return True

    def _has_clickable_parent(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        parent_id = element.parent_id

        if parent_id is None:
            return False

        parent = state.elements.get(parent_id)

        if parent is None:
            return False

        return parent.role.lower() in {
            "button",
            "link",
            "checkbox",
            "radio",
            "combobox",
            "menuitem",
            "menuitemcheckbox",
            "menuitemradio",
            "option",
            "tab",
            "treeitem",
            "switch",
        }

    def _text_input_has_value(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        """
        WebArena accessibility tree often represents typed input value as a
        StaticText child under the textbox.

        Example:
            [10] textbox 'Username *'
                    [47] StaticText 'admin'
        """

        for child_id in element.children_ids:
            child = state.elements.get(child_id)

            if child is None:
                continue

            if child.role.lower() == "statictext" and child.name.strip():
                return True

        return False

    def _extract_tab_indices(self, state: GUIState) -> list[int]:
        tab_indices: list[int] = []

        for match in re.finditer(r"Tab\s+(\d+)", state.observation_text):
            tab_indices.append(int(match.group(1)))

        if not tab_indices:
            tab_indices.append(0)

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