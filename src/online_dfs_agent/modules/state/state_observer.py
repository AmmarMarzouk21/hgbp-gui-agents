from __future__ import annotations

import hashlib
import re
from typing import Any

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState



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
        Build the representation used only for state hashing.

        The original observation_text remains unchanged and continues to
        contain all element IDs and browser metadata needed by the LLM and
        action binder.
        """
        lines: list[str] = []

        for raw_line in text.splitlines():
            line = raw_line.strip()

            if not line:
                continue

            line = re.sub(r"\s+", " ", line)

            # Chromium/WebArena can expose a changing or malformed tab index
            # for the same page:
            #
            #   Tab 0 (current): Magento Admin
            #   Tab 1 (current): Magento Admin
            #   Tab {idx} (current): Magento Admin
            #
            # The tab number is not meaningful for DFS state identity.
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

            # Magento may leave busy=1 permanently even when the page is
            # fully usable. Busy therefore must not affect state identity.
            line = re.sub(
                r"\s*busy:\s*(?:0|1|True|False)",
                "",
                line,
                flags=re.IGNORECASE,
            )

            if self.strip_element_ids_from_state_id:
                line = re.sub(
                    r"^\[(\d+)\]\s*",
                    "[ID] ",
                    line,
                )

            # Remove only standalone loading indicators. Do not remove a line
            # that contains meaningful information in addition to "Loading".
            if re.fullmatch(
                r"(?:\[ID\]\s+)?"
                r"(?:StaticText|generic|status|alert)?\s*"
                r"'?Loading(?:\.\.\.)?'?",
                line,
                flags=re.IGNORECASE,
            ):
                continue

            # Chromium may alternate between semantic and layout-table roles
            # for the same visible table cell.
            line = re.sub(
                r"^(\[ID\]\s+)"
                r"(?:LayoutTableCell|gridcell|columnheader|rowheader)\b",
                r"\1tablecell",
                line,
            )

            # Same issue for rows.
            line = re.sub(
                r"^(\[ID\]\s+)"
                r"(?:LayoutTableRow|row)\b",
                r"\1tablerow",
                line,
            )

            # required=False contains no useful state information and appears
            # inconsistently depending on the inferred accessibility role.
            line = re.sub(
                r"\s+required:\s*False\b",
                "",
                line,
            )

            line = re.sub(r"\s+", " ", line).strip()

            if line:
                lines.append(line)

        return "\n".join(lines)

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