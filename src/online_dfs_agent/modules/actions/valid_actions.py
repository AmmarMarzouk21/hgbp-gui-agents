from __future__ import annotations

import random
import re
from dataclasses import dataclass

from online_dfs_agent.modules.actions.action_generator_context import (
    ActionHistoryRecord,
)
from online_dfs_agent.modules.actions.gui_action import (
    ActionTypes,
    GUIAction,
)
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState
from online_dfs_agent.utils.constants import (
    MAX_PAGE_NUMBER,
    SPECIAL_KEYS,
    TYPING_MAX_LENGTH,
)
from online_dfs_agent.modules.actions.element_context import (
    clean_context_keyword,
)

EXCLUDED_LINK_NAMES = {
    "privacy policy",
    "report an issue",
    "find partners & extensions",
    "go to advanced reporting",
    "advanced reporting",
    "what is this?",
}

CLICKABLE_ROLES = frozenset(
    {
        "button",
        "link",
        "checkbox",
        "radio",
        # "combobox",
        # "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "option",
        "tab",
        "treeitem",
        "switch",
        # "slider",
        # "spinbutton",
        "generic",
        # "textbox",
        # "searchbox",
    }
)

HOVERABLE_ROLES = frozenset(
    {
        "button",
        "link",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "option",
        "tab",
        "treeitem",
    }
)

TYPEABLE_ROLES = frozenset(
    {
        "textbox",
        "searchbox",
        "combobox",
        "spinbutton",
    }
)

TABLE_ROLES = frozenset(
    {
        "table",
        "grid",
        "treegrid",
    }
)

ROW_ROLES = frozenset(
    {
        "row",
        "tablerow",
    }
)


@dataclass
class ValidActions:
    """
    Generates mechanically valid WebArena actions from a GUIState.

    Nested accessibility nodes that belong to the same visual control are
    mapped to one representative interactive element.

    Example:

        tab
            link
                StaticText

    produces only one click action targeting the outer tab.
    """

    dummy_text: str = "dummy"
    dummy_stop_answer: str = "done"
    
    # For large tables, generate actions only for the first data rows.
    max_rows_per_table: int = 20

    include_click: bool = True
    include_hover: bool = False
    include_type: bool = True

    include_scroll: bool = False
    include_press: bool = False

    include_new_tab: bool = False
    include_close_tab: bool = False
    include_tab_focus: bool = True

    include_go_back: bool = False
    include_go_forward: bool = False
    include_goto_current_url: bool = False

    include_stop: bool = False

    # If a textbox already contains a value, do not generate another
    # type action for it.
    skip_filled_text_inputs: bool = False
    
    randomize_action_order: bool = False
    action_order_seed: int = 1

    scroll_directions: tuple[str, ...] = (
        "down",
        "up",
    )

    # 1 means type and then press Enter. For now, only generate normal
    # typing actions because Enter can submit forms prematurely.
    type_enter_flags: tuple[int, ...] = (0,)
    

    def get_available_actions(
        self,
        state: GUIState,
        last_action_record: ActionHistoryRecord | None = None,
    ) -> list[GUIAction]:
        raw_actions: list[str] = []

        raw_actions.extend(
            self._element_actions(
                state=state,
                last_action_record=last_action_record,
            )
        )
        raw_actions.extend(
            self._global_actions(state)
        )

        actions = self._to_gui_actions(raw_actions)
        if self.randomize_action_order:
            random.seed(self.action_order_seed)
            random.shuffle(actions)
        return actions

    def _element_actions(
        self,
        state: GUIState,
        last_action_record: ActionHistoryRecord | None = None,
    ) -> list[str]:
        raw_actions: list[str] = []

        excluded_row_ids = (
            self._excluded_table_row_ids(state)
        )

        seen_click_targets: set[int] = set()
        seen_hover_targets: set[int] = set()

        dummy_text = self.dummy_text[
            :TYPING_MAX_LENGTH
        ]

        for element_id in state.element_ids:
            element = state.elements.get(element_id)

            if element is None:
                continue
            
            if self._is_inside_excluded_row(
                element=element,
                state=state,
                excluded_row_ids=excluded_row_ids,
            ):
                continue

            if self.include_click:
                click_target = (
                    self._representative_interaction_target(
                        element=element,
                        state=state,
                        allowed_roles=CLICKABLE_ROLES,
                        skip_selected_tabs=True,
                    )
                )

                if (
                    click_target is not None
                    and click_target.element_id
                    not in seen_click_targets
                    and not self._repeats_last_click(
                        element=click_target,
                        last_action_record=last_action_record,
                    )
                    and not self._is_excluded_link(
                        click_target
                    )
                ):
                    raw_actions.append(
                        f"click [{click_target.element_id}]"
                    )
                    seen_click_targets.add(
                        click_target.element_id
                    )

            if self.include_hover:
                hover_target = (
                    self._representative_interaction_target(
                        element=element,
                        state=state,
                        allowed_roles=HOVERABLE_ROLES,
                        skip_selected_tabs=False,
                    )
                )

                if (
                    hover_target is not None
                    and hover_target.element_id
                    not in seen_hover_targets
                ):
                    raw_actions.append(
                        f"hover [{hover_target.element_id}]"
                    )
                    seen_hover_targets.add(
                        hover_target.element_id
                    )

            if (
                self.include_type
                and self._is_typeable_element(
                    element=element,
                    state=state,
                )
            ):
                for enter_flag in self.type_enter_flags:
                    raw_actions.append(
                        f"type [{element.element_id}] "
                        f"[{dummy_text}] "
                        f"[{enter_flag}]"
                    )

        return raw_actions
    
    
    def _repeats_last_click(
        self,
        element: GUIElement,
        last_action_record: ActionHistoryRecord | None,
    ) -> bool:
        """
        Remove an immediate repeated click when both the accessibility
        element ID and element name are unchanged.
        """
        if last_action_record is None:
            return False

        previous_action = last_action_record.action

        if previous_action.action_type != ActionTypes.CLICK:
            return False

        if previous_action.element_id is None:
            return False

        if str(previous_action.element_id) != str(element.element_id):
            return False

        previous_name = self._normalize_element_name(
            last_action_record.target_name or ""
        )
        current_name = self._normalize_element_name(
            element.name
        )

        if not previous_name or not current_name:
            return False

        return previous_name == current_name


    @staticmethod
    def _normalize_element_name(
        value: str,
    ) -> str:
        return re.sub(
            r"\s+",
            " ",
            value,
        ).strip().casefold()
    
    def _excluded_table_row_ids(
        self,
        state: GUIState,
    ) -> set[int]:
        """
        Return data-row IDs that occur after the configured table-row limit.

        Header rows containing columnheader elements are not counted as
        data rows.
        """
        rows_by_table: dict[
            int,
            list[GUIElement],
        ] = {}

        for element_id in state.element_ids:
            element = state.elements.get(element_id)

            if element is None:
                continue

            if element.role.lower() not in ROW_ROLES:
                continue

            table = self._nearest_table(
                element=element,
                state=state,
            )

            if table is None:
                continue

            if self._row_contains_column_header(
                row=element,
                state=state,
            ):
                continue

            rows_by_table.setdefault(
                table.element_id,
                [],
            ).append(element)

        excluded_row_ids: set[int] = set()

        for rows in rows_by_table.values():
            if len(rows) <= self.max_rows_per_table:
                continue

            for row in rows[
                self.max_rows_per_table:
            ]:
                excluded_row_ids.add(
                    row.element_id
                )

        return excluded_row_ids


    def _nearest_table(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> GUIElement | None:
        """
        Find the nearest table ancestor of an element.
        """
        parent_id = element.parent_id

        while parent_id is not None:
            parent = state.elements.get(parent_id)

            if parent is None:
                return None

            if parent.role.lower() in TABLE_ROLES:
                return parent

            parent_id = parent.parent_id

        return None


    def _row_contains_column_header(
        self,
        row: GUIElement,
        state: GUIState,
    ) -> bool:
        """
        Determine whether a row is a table-header row.
        """
        pending = list(row.children_ids)

        while pending:
            child_id = pending.pop(0)
            child = state.elements.get(child_id)

            if child is None:
                continue

            if child.role.lower() == "columnheader":
                return True

            pending.extend(child.children_ids)

        return False


    def _is_inside_excluded_row(
        self,
        element: GUIElement,
        state: GUIState,
        excluded_row_ids: set[int],
    ) -> bool:
        """
        Check whether an element belongs to a table row beyond the limit.
        """
        current: GUIElement | None = element

        while current is not None:
            if current.element_id in excluded_row_ids:
                return True

            if current.parent_id is None:
                return False

            current = state.elements.get(
                current.parent_id
            )

        return False

    def _representative_interaction_target(
        self,
        element: GUIElement,
        state: GUIState,
        allowed_roles: frozenset[str],
        skip_selected_tabs: bool,
    ) -> GUIElement | None:
        """
        Find one representative interactive element for an accessibility
        node and its ancestors.

        The outermost interactive ancestor is selected.

        Examples:

            tab -> link -> StaticText
                returns the tab

            link -> img
                returns the link

            button -> StaticText
                returns the button
        """

        current: GUIElement | None = element
        interactive_chain: list[GUIElement] = []

        while current is not None:
            role = current.role.lower()

            if role in allowed_roles:
                if role != "generic":
                    interactive_chain.append(current)

                elif (
                    current.element_id == element.element_id
                    and not current.children_ids
                    and not self._is_noisy_generic(current)
                ):
                    interactive_chain.append(current)

            if current.parent_id is None:
                break

            current = state.elements.get(
                current.parent_id
            )

        if not interactive_chain:
            return None

        # The list starts with the nearest interactive node and moves
        # upward. The final item is the outermost interactive ancestor.
        representative = interactive_chain[-1]

        if self._is_disabled(representative):
            return None

        if (
            skip_selected_tabs
            and representative.role.lower() == "tab"
            and self._has_true_property(
                representative,
                "selected",
            )
        ):
            # Clicking the already-selected tab is a no-op.
            return None

        return representative

    @staticmethod
    def _is_noisy_generic(
        element: GUIElement,
    ) -> bool:
        name = element.name or ""

        # Remove Magento icon glyphs.
        name = re.sub(
            r"[\ue000-\uf8ff]",
            " ",
            name,
        )
        name = re.sub(r"\s+", " ", name).strip()

        if not name:
            return True

        noise = (
            "loading",
            "the information in this tab has been changed",
            "this tab contains invalid data",
            "please resolve this before saving",
            "undefined",
        )

        normalized = name.casefold()

        return any(
            item in normalized
            for item in noise
        )

    @staticmethod
    def _is_disabled(
        element: GUIElement,
    ) -> bool:
        return ValidActions._has_true_property(
            element,
            "disabled",
        )

    @staticmethod
    def _has_true_property(
        element: GUIElement,
        property_name: str,
    ) -> bool:
        return (
            re.search(
                rf"\b{re.escape(property_name)}"
                rf":\s*True\b",
                element.raw_line,
                flags=re.IGNORECASE,
            )
            is not None
        )

    def _is_typeable_element(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        role = element.role.lower()

        if role not in TYPEABLE_ROLES:
            return False

        if self._is_disabled(element):
            return False

        if (
            self.skip_filled_text_inputs
            and self._text_input_has_value(
                element=element,
                state=state,
            )
        ):
            return False

        return True

    def _text_input_has_value(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> bool:
        """
        WebArena often represents a textbox value as a StaticText child.

        Example:

            textbox 'Username'
                StaticText 'admin'
        """

        for child_id in element.children_ids:
            child = state.elements.get(child_id)

            if child is None:
                continue

            if (
                child.role.lower() == "statictext"
                and child.name.strip()
            ):
                return True

        # Some accessibility trees expose the value as an attribute on
        # the input element itself.
        value_match = re.search(
            r"\bvalue:\s*'([^']*)'",
            element.raw_line,
        )

        if (
            value_match is not None
            and value_match.group(1).strip()
        ):
            return True

        return False

    def _global_actions(
        self,
        state: GUIState,
    ) -> list[str]:
        raw_actions: list[str] = []

        if self.include_scroll:
            for direction in self.scroll_directions:
                raw_actions.append(
                    f"scroll [{direction}]"
                )

        if self.include_press:
            for key in SPECIAL_KEYS:
                raw_actions.append(
                    f"press [{key}]"
                )

        if self.include_new_tab:
            raw_actions.append("new_tab")

        if self.include_close_tab:
            raw_actions.append("close_tab")

        if self.include_tab_focus:
            for tab_index in self._extract_tab_indices(
                state
            ):
                raw_actions.append(
                    f"tab_focus [{tab_index}]"
                )

        if self.include_go_back:
            raw_actions.append("go_back")

        if self.include_go_forward:
            raw_actions.append("go_forward")

        if (
            self.include_goto_current_url
            and state.url
        ):
            raw_actions.append(
                f"goto [{state.url}]"
            )

        if self.include_stop:
            raw_actions.append(
                f"stop [{self.dummy_stop_answer}]"
            )

        return raw_actions

    def _extract_tab_indices(
        self,
        state: GUIState,
    ) -> list[int]:
        tab_indices = [
            int(match.group(1))
            for match in re.finditer(
                r"Tab\s+(\d+)",
                state.observation_text,
            )
        ]

        current_match = re.search(
            r"Tab\s+(\d+)\s+\(current\)",
            state.observation_text,
        )

        current_index = (
            int(current_match.group(1))
            if current_match
            else None
        )

        return [
            tab_index
            for tab_index in sorted(set(tab_indices))
            if tab_index != current_index
        ][:MAX_PAGE_NUMBER]

    def _to_gui_actions(
        self,
        raw_actions: list[str],
    ) -> list[GUIAction]:
        actions: list[GUIAction] = []
        seen_raw_actions: set[str] = set()

        for raw_action in raw_actions:
            if raw_action in seen_raw_actions:
                continue

            try:
                action = GUIAction.from_raw(
                    raw_action
                )
            except Exception as exc:
                print(
                    "ValidActions: failed to parse action:",
                    raw_action,
                    exc,
                )
                continue

            actions.append(action)
            seen_raw_actions.add(raw_action)

        return actions
    
    @staticmethod
    def _is_excluded_link(
        element: GUIElement,
    ) -> bool:
        if element.role.lower() != "link":
            return False

        name = clean_context_keyword(
            element.name or ""
        )

        if not name:
            return False

        return name.casefold() in EXCLUDED_LINK_NAMES