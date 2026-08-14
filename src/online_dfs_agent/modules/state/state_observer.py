from __future__ import annotations
from dataclasses import dataclass, field

import hashlib
import re
from typing import Any

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState


ROW_ROLE_NAMES = frozenset(
    {
        "row",
        "tablerow",
        "layouttablerow",
    }
)

@dataclass
class _CanonicalNode:
    source_role: str
    line: str
    children: list["_CanonicalNode"] = field(
        default_factory=list
    )

class StateObserver:
    """
    Convert WebArena observations into GUIState objects.

    The full observation is preserved for:
    - LLM context
    - element extraction
    - action binding

    Only canonical_text is cleaned before computing state_id.
    This prevents transient browser metadata such as busy and focus flags
    from creating unnecessary DFS states.
    """

    def __init__(
        self,
        hash_size: int = 16,
        strip_element_ids_from_state_id: bool = True,
        strip_focus_flags: bool = True,
    ):
        self.hash_size = hash_size
        self.strip_element_ids_from_state_id = (
            strip_element_ids_from_state_id
        )
        self.strip_focus_flags = strip_focus_flags

    def to_state(
        self,
        observation: Any,
        info: dict[str, Any] | None = None,
        path_actions: list[GUIAction]
        | tuple[GUIAction, ...]
        | None = None,
        path_source_states: list[GUIState]
        | tuple[GUIState, ...]
        | None = None,
    ) -> GUIState:
        raw_observation_text = self._extract_observation_text(
            observation
        )

        (
            observation_text,
            browser_id_by_agent_id,
        ) = self._replace_browser_ids_with_agent_ids(
            raw_observation_text
        )

        canonical_text = self._canonicalize_observation_text(
            observation_text
        )

        url = self._extract_url(info)
        title = self._extract_title(observation_text)

        elements = self._parse_elements(observation_text)
        element_ids = self._extract_element_ids(
            observation_text
        )

        state_id = self._make_state_id(
            canonical_text=canonical_text,
            url=url,
        )

        path_actions_tuple = tuple(path_actions or ())
        
        path_source_states_tuple = tuple(
            path_source_states or ()
        )

        if (
            len(path_actions_tuple)
            != len(path_source_states_tuple)
        ):
            raise ValueError(
                "path_actions and path_source_states "
                "must have the same length"
            )

        return GUIState(
            state_id=state_id,
            observation_text=observation_text,
            canonical_text=canonical_text,
            url=url,
            title=title,
            element_ids=element_ids,
            elements=elements,
            browser_id_by_agent_id=browser_id_by_agent_id,
            path_actions=path_actions_tuple,
            path_source_states=path_source_states_tuple,
            depth=len(path_actions_tuple),
            raw_observation=observation,
            metadata=info or {},
        )

    def _make_state_id(
        self,
        canonical_text: str,
        url: str | None,
    ) -> str:
        payload = f"url={url or ''}\n{canonical_text}"
        digest = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()
        return digest[: self.hash_size]

    def _extract_observation_text(
        self,
        observation: Any,
    ) -> str:
        if isinstance(observation, str):
            return observation

        if isinstance(observation, dict):
            preferred_keys = (
                "text",
                "accessibility_tree",
                "a11y_tree",
                "observation",
            )

            parts: list[str] = []

            for key in preferred_keys:
                value = observation.get(key)

                if isinstance(value, str) and value.strip():
                    parts.append(value)

            if parts:
                return "\n".join(parts)

            # Avoid converting screenshots or image arrays into
            # extremely large strings.
            fallback_parts: list[str] = []

            for value in observation.values():
                if isinstance(value, str) and value.strip():
                    fallback_parts.append(value)

            return "\n".join(fallback_parts)

        return str(observation)

    def _canonicalize_observation_text(
        self,
        text: str,
    ) -> str:
        """
        Build the single canonical representation used for state hashing.

        Complete data-row subtrees are sorted among sibling rows. Therefore,
        table-row ordering does not affect state identity, while row contents,
        cell relationships, menu states, selected tabs, values, and other
        properties still do.
        """
        top_level_items: list[
            str | _CanonicalNode
        ] = []

        stack: list[
            tuple[int, _CanonicalNode]
        ] = []

        for raw_line in text.splitlines():
            if not raw_line.strip():
                continue

            element_match = re.match(
                r"^(\s*)\[(\d+)\]\s+"
                r"([A-Za-z0-9_]+)\s*(.*)$",
                raw_line,
            )

            if element_match is None:
                canonical_line = (
                    self._canonicalize_non_element_line(
                        raw_line
                    )
                )

                if canonical_line:
                    top_level_items.append(
                        canonical_line
                    )

                continue

            (
                indentation,
                _element_id,
                source_role,
                rest,
            ) = element_match.groups()

            canonical_line = (
                self._canonicalize_element_line(
                    source_role=source_role,
                    rest=rest,
                )
            )

            if canonical_line is None:
                continue

            depth = len(
                indentation.expandtabs(4)
            )

            node = _CanonicalNode(
                source_role=source_role.casefold(),
                line=canonical_line,
            )

            while (
                stack
                and stack[-1][0] >= depth
            ):
                stack.pop()

            if stack:
                stack[-1][1].children.append(
                    node
                )
            else:
                top_level_items.append(node)

            stack.append((depth, node))

        canonical_lines: list[str] = []

        for item in top_level_items:
            if isinstance(item, str):
                canonical_lines.append(item)
                continue

            self._sort_data_rows_recursively(
                item
            )

            canonical_lines.extend(
                self._serialize_canonical_node(
                    item
                )
            )

        return "\n".join(canonical_lines)
    
    def _canonicalize_non_element_line(
        self,
        raw_line: str,
    ) -> str:
        line = re.sub(
            r"\s+",
            " ",
            raw_line,
        ).strip()

        # Ignore changing tab indices.
        line = re.sub(
            r"^Tab\s+(?:\d+|\{idx\})"
            r"(\s+\(current\))?:",
            r"Tab\1:",
            line,
            flags=re.IGNORECASE,
        )

        if self.strip_focus_flags:
            line = re.sub(
                r"\s*focused:\s*(?:True|False)",
                "",
                line,
                flags=re.IGNORECASE,
            )

        line = re.sub(
            r"\s*busy:\s*(?:0|1|True|False)",
            "",
            line,
            flags=re.IGNORECASE,
        )

        return re.sub(
            r"\s+",
            " ",
            line,
        ).strip()


    def _canonicalize_element_line(
        self,
        source_role: str,
        rest: str,
    ) -> str | None:
        role = self._canonical_role(
            source_role
        )

        cleaned_rest = rest.strip()
        
        cleaned_rest = re.sub(
            r"'notice-[A-Za-z0-9]+'",
            "'notice-<dynamic>'",
            cleaned_rest,
        )

        if self.strip_focus_flags:
            cleaned_rest = re.sub(
                r"\s*focused:\s*(?:True|False)",
                "",
                cleaned_rest,
                flags=re.IGNORECASE,
            )

        cleaned_rest = re.sub(
            r"\s*busy:\s*(?:0|1|True|False)",
            "",
            cleaned_rest,
            flags=re.IGNORECASE,
        )

        cleaned_rest = re.sub(
            r"\s+required:\s*False\b",
            "",
            cleaned_rest,
            flags=re.IGNORECASE,
        )

        cleaned_rest = re.sub(
            r"\s+",
            " ",
            cleaned_rest,
        ).strip()

        line = (
            f"{role} {cleaned_rest}"
            if cleaned_rest
            else role
        )

        # Remove only standalone loading nodes.
        if re.fullmatch(
            r"(?:statictext|generic|status|alert)?"
            r"\s*'?Loading(?:\.\.\.)?'?",
            line,
            flags=re.IGNORECASE,
        ):
            return None

        return line


    @staticmethod
    def _canonical_role(
        role: str,
    ) -> str:
        normalized_role = role.casefold()

        role_mapping = {
            # Row-role variations
            "row": "tablerow",
            "tablerow": "tablerow",
            "layouttablerow": "tablerow",

            # Cell-role variations
            "cell": "tablecell",
            "gridcell": "tablecell",
            "layouttablecell": "tablecell",
            "columnheader": "tablecell",
            "rowheader": "tablecell",
        }

        return role_mapping.get(
            normalized_role,
            normalized_role,
        )


    def _sort_data_rows_recursively(
        self,
        node: _CanonicalNode,
    ) -> None:
        """
        Sort complete sibling data-row subtrees.

        This works whether rows are directly under a table or nested beneath
        rowgroup/generic/grid wrappers.
        """
        for child in node.children:
            self._sort_data_rows_recursively(
                child
            )

        data_row_positions: list[int] = []

        for index, child in enumerate(
            node.children
        ):
            if not self._is_row_node(child):
                continue

            if self._is_table_header_row(
                child
            ):
                continue

            data_row_positions.append(index)

        if len(data_row_positions) < 2:
            return

        sorted_rows = sorted(
            (
                node.children[index]
                for index in data_row_positions
            ),
            key=lambda row: (
                self._canonical_node_signature(
                    row
                ).casefold()
            ),
        )

        for index, sorted_row in zip(
            data_row_positions,
            sorted_rows,
        ):
            node.children[index] = sorted_row


    @staticmethod
    def _is_row_node(
        node: _CanonicalNode,
    ) -> bool:
        return (
            node.source_role.casefold()
            in ROW_ROLE_NAMES
        )


    def _is_table_header_row(
        self,
        node: _CanonicalNode,
    ) -> bool:
        """
        A header row contains a columnheader descendant.

        rowheader is not used here because a normal data row may legitimately
        use its first cell as a rowheader.
        """
        if (
            node.source_role.casefold()
            == "columnheader"
        ):
            return True

        return any(
            self._is_table_header_row(
                child
            )
            for child in node.children
        )


    def _canonical_node_signature(
        self,
        node: _CanonicalNode,
    ) -> str:
        return "\n".join(
            self._serialize_canonical_node(
                node
            )
        )


    def _serialize_canonical_node(
        self,
        node: _CanonicalNode,
        depth: int = 0,
    ) -> list[str]:
        lines = [
            f"{'  ' * depth}{node.line}"
        ]

        for child in node.children:
            lines.extend(
                self._serialize_canonical_node(
                    child,
                    depth=depth + 1,
                )
            )

        return lines

    def _extract_url(
        self,
        info: dict[str, Any] | None,
    ) -> str | None:
        if not info or "page" not in info:
            return None

        page = info["page"]
        return getattr(page, "url", None)

    def _extract_title(
        self,
        observation_text: str,
    ) -> str | None:
        tab_match = re.search(
            r"Tab\s+(?:\d+|\{idx\})"
            r"\s+\(current\):\s*(.+)",
            observation_text,
        )

        if tab_match:
            return tab_match.group(1).strip()

        root_match = re.search(
            r"RootWebArea\s+'([^']+)'",
            observation_text,
        )

        if root_match:
            return root_match.group(1).strip()

        return None

    def _extract_element_ids(
        self,
        observation_text: str,
    ) -> tuple[int, ...]:
        ids: list[int] = []

        for match in re.finditer(
            r"^\s*\[(\d+)\]",
            observation_text,
            re.MULTILINE,
        ):
            ids.append(int(match.group(1)))

        return tuple(ids)

    def _extract_element_name(
        self,
        text: str,
    ) -> str:
        match = re.search(r"'([^']*)'", text)

        if match:
            return match.group(1)

        return ""

    def _parse_elements(
        self,
        observation_text: str,
    ) -> dict[int, GUIElement]:
        elements: dict[int, GUIElement] = {}
        stack: list[tuple[int, int]] = []
        children: dict[int, list[int]] = {}

        for line in observation_text.splitlines():
            match = re.match(
                r"^(\s*)\[(\d+)\]\s+"
                r"([A-Za-z0-9_]+)\s*(.*)$",
                line,
            )

            if not match:
                continue

            (
                indent,
                element_id_text,
                role,
                rest,
            ) = match.groups()

            element_id = int(element_id_text)
            depth = len(indent)
            name = self._extract_element_name(rest)

            while stack and stack[-1][0] >= depth:
                stack.pop()

            parent_id = (
                stack[-1][1]
                if stack
                else None
            )

            element = GUIElement(
                element_id=element_id,
                role=role,
                name=name,
                depth=depth,
                raw_line=line.strip(),
                parent_id=parent_id,
            )

            elements[element_id] = element

            if parent_id is not None:
                children.setdefault(
                    parent_id,
                    [],
                ).append(element_id)

            stack.append((depth, element_id))

        for element_id, child_ids in children.items():
            elements[element_id].children_ids = tuple(
                child_ids
            )

        return elements

    def _replace_browser_ids_with_agent_ids(
        self,
        text: str,
    ) -> tuple[str, dict[int, int]]:
        """
        Replace temporary Chromium IDs with deterministic agent IDs.

        Agent IDs are assigned according to accessibility-tree order:

            first element  -> agent ID 1
            second element -> agent ID 2
            ...

        Returns:
            normalized observation text
            mapping: agent ID -> current Chromium ID
        """
        normalized_lines: list[str] = []
        browser_id_by_agent_id: dict[int, int] = {}

        next_agent_id = 1

        for line in text.splitlines():
            match = re.match(
                r"^(\s*)\[(\d+)\](.*)$",
                line,
            )

            if not match:
                normalized_lines.append(line)
                continue

            (
                indent,
                browser_id_text,
                remainder,
            ) = match.groups()

            browser_id = int(browser_id_text)
            agent_id = next_agent_id
            next_agent_id += 1

            browser_id_by_agent_id[
                agent_id
            ] = browser_id

            normalized_lines.append(
                f"{indent}[{agent_id}]{remainder}"
            )

        return (
            "\n".join(normalized_lines),
            browser_id_by_agent_id,
        )