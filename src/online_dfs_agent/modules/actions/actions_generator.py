from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Protocol

from online_dfs_agent.modules.actions.action_generator_context import ActionGenerationContext
from online_dfs_agent.modules.actions.gui_action import ActionTypes, GUIAction
from online_dfs_agent.modules.actions.valid_actions import ValidActions
from online_dfs_agent.modules.llm.llm_client import (
    LLMClientProtocol,
    OpenAICompatibleLLMClient,
)
from online_dfs_agent.modules.memory.failure_memory import FailedPathRecord
from online_dfs_agent.modules.planning.task_plan import TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState
from online_dfs_agent.utils.constants import TYPING_MAX_LENGTH


class ActionGeneratorProtocol(Protocol):
    def get_available_actions(
        self,
        state: GUIState,
        context: ActionGenerationContext | None = None,
    ) -> list[GUIAction | str]:
        ...


@dataclass
class MockActionGenerator:
    actions: tuple[GUIAction | str, ...] = ()

    def get_available_actions(
        self,
        state: GUIState,
        context: ActionGenerationContext | None = None,
    ) -> list[GUIAction | str]:
        return list(self.actions)


@dataclass
class LLMActionGenerator:
    """
    Filters possible WebArena actions.

    Output invariant:
        The returned actions preserve the original order of candidate actions.
    """

    llm_client: LLMClientProtocol = field(default_factory=OpenAICompatibleLLMClient)
    base_action_generator: ValidActions = field(default_factory=ValidActions)

    temperature: float = 0.0
    max_tokens: int = 1024

    max_current_observation_chars: int = 35000
    max_history_actions: int = 10
    max_history_observations: int = 2
    max_failed_paths: int = 5

    def get_available_actions(
        self,
        state: GUIState,
        context: ActionGenerationContext | None = None,
    ) -> list[GUIAction]:
        all_actions = tuple(self.base_action_generator.get_available_actions(state))
        
        print("LLMActionGenerator: Found", len(all_actions), "candidate actions.")
        if context is None:
            context = ActionGenerationContext(
                task_instruction="",
                current_state=state,
                all_actions=all_actions,
            )
        else:
            context = replace(
                context,
                current_state=state,
                all_actions=all_actions,
            )

        user_prompt = self._user_prompt(context, candidates=all_actions)
        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        print("LLMActionGenerator response:", response)

        kept_actions = self._parse_response_preserve_candidate_order(
            response=response,
            candidates=all_actions,
        )
        
        print("LLMActionGenerator kept:", [action.to_raw() for action in kept_actions])

        return kept_actions

    
    def _system_prompt(self) -> str:
        return (
            "You are the action-filtering module of a WebArena GUI agent. "
            "Your job is only to remove actions that make no sense. "
            "Do not rank actions. "
            "Do not choose the best action. "
            "Do not decide task completion. "
            "Do not decide backtracking. "
            "When unsure, keep the action. "
            "Return JSON only."
        )

    def _user_prompt(
        self,
        context: ActionGenerationContext,
        candidates: tuple[GUIAction, ...],
    ) -> str:
        current_observation = self._truncate_observation(
            context.current_state.observation_text
        )
        
        formatted_candidates = self._format_candidate_actions(candidates, context.current_state)
        print("LLMActionGenerator: Candidate actions:", formatted_candidates)

        return f"""
        Task:
        {context.task_instruction}

        Subtasks:
        {context.plan_text()}

        Current URL:
        {context.current_state.url}

        Current page title:
        {context.current_state.title}

        Recent actions:
        {context.recent_action_text(max_actions=self.max_history_actions)}

        Recent observations:
        {context.recent_observation_text(
            max_observations=self.max_history_observations
        )}

        Failed trajectories:
        {self._format_failed_paths(context.failed_paths)}

        Current observation:
        {current_observation}

        Candidate actions:
        {formatted_candidates}

        {ACTIONS_PROMPT}
        """.strip()

    def _format_candidate_actions(
        self,
        candidates: tuple[GUIAction, ...],
        state: GUIState,
    ) -> str:
        lines: list[str] = []

        for index, action in enumerate(candidates, start=1):
            candidate_id = self._candidate_id(index)
            element = self._element_for_action(action, state)

            if action.action_type == ActionTypes.TYPE:
                response_rule = (
                    "TYPE: keep ID and provide one type_rewrites entry"
                )
            else:
                response_rule = (
                    "KEEP_ID_ONLY: never include in type_rewrites"
                )

            lines.append(
                f"{candidate_id} | "
                f"raw={action.to_raw()} | "
                f"action_type={action.action_type.name} | "
                f"response_rule={response_rule} | "
                f"{self._format_action_context(element, state)}"
            )

        return "\n".join(lines)

    def _format_failed_paths(
        self,
        failed_paths: tuple[FailedPathRecord, ...],
    ) -> str:
        if not failed_paths:
            return "No failed trajectories recorded yet."

        recent = failed_paths[-self.max_failed_paths:]
        lines: list[str] = []

        for index, record in enumerate(recent, start=1):
            actions = " -> ".join(
                action.to_raw()
                for action in record.path_actions
            )

            lines.append(
                f"{index}. reason={record.reason}; "
                f"source_state={record.source_state_id}; "
                f"target_state={record.target_state_id}; "
                f"actions={actions or 'none'}"
            )

        return "\n".join(lines)

    def _parse_response_preserve_candidate_order(
        self,
        response: str,
        candidates: tuple[GUIAction, ...],
    ) -> list[GUIAction]:
        """
        Parse the LLM response while preserving candidate order.

        CLICK candidates are kept unchanged.
        TYPE candidates are kept only when the model supplies a valid
        rewrite for the same target element and Enter flag.
        """
        try:
            data = self._parse_json(response)
        except ValueError as exc:
            print(
                "Could not parse action-generator response:",
                exc,
            )
            return []

        raw_keep_ids = data.get(
            "keep_candidate_ids",
            [],
        )
        raw_type_rewrites = data.get(
            "type_rewrites",
            {},
        )

        if not isinstance(raw_keep_ids, list):
            print("keep_candidate_ids must be a list.")
            return []

        if not isinstance(raw_type_rewrites, dict):
            print("type_rewrites must be an object.")
            raw_type_rewrites = {}

        candidate_by_id: dict[str, GUIAction] = {
            self._candidate_id(index): candidate
            for index, candidate in enumerate(
                candidates,
                start=1,
            )
        }

        keep_ids: set[str] = set()

        for item in raw_keep_ids:
            if not isinstance(item, str):
                continue

            candidate_id = item.strip().upper()

            if candidate_id not in candidate_by_id:
                print(
                    "Invalid candidate ID returned by LLM:",
                    item,
                )
                continue

            keep_ids.add(candidate_id)

        type_rewrites: dict[str, GUIAction] = {}

        for raw_candidate_id, raw_action in raw_type_rewrites.items():
            if not isinstance(raw_candidate_id, str):
                continue

            candidate_id = raw_candidate_id.strip().upper()

            if candidate_id not in keep_ids:
                continue

            candidate = candidate_by_id.get(candidate_id)

            if candidate is None:
                print(
                    "Invalid type rewrite candidate ID:",
                    raw_candidate_id,
                )
                continue

            if candidate.action_type != ActionTypes.TYPE:
                print(
                    "Ignoring type rewrite for non-type candidate:",
                    candidate_id,
                )
                continue

            if not isinstance(raw_action, str):
                continue

            rewritten_action = self._parse_type_rewrite(
                raw_action
            )

            if rewritten_action is None:
                print(
                    "Failed to parse type rewrite action:",
                    raw_action,
                )
                continue

            if rewritten_action.action_type != ActionTypes.TYPE:
                continue

            if rewritten_action.text is None:
                continue

            if len(rewritten_action.text) > TYPING_MAX_LENGTH:
                print(
                    "Type rewrite exceeds maximum text length:",
                    candidate_id,
                )
                continue

            if (
                self._type_action_key(candidate)
                != self._type_action_key(rewritten_action)
            ):
                print(
                    "Type rewrite changed the target element "
                    "or Enter flag:",
                    candidate_id,
                )
                continue

            type_rewrites[candidate_id] = rewritten_action

        kept_actions: list[GUIAction] = []

        for index, candidate in enumerate(
            candidates,
            start=1,
        ):
            candidate_id = self._candidate_id(index)

            if candidate_id not in keep_ids:
                continue

            if candidate.action_type == ActionTypes.TYPE:
                rewritten_action = type_rewrites.get(
                    candidate_id
                )

                if rewritten_action is None:
                    print(
                        "Selected TYPE candidate has no valid rewrite:",
                        candidate_id,
                    )
                    continue

                kept_actions.append(rewritten_action)
                continue

            kept_actions.append(candidate)

        return kept_actions

    def _parse_type_rewrite(
        self,
        raw_action: str,
    ) -> GUIAction | None:
        """
        Accepts:
            type [10] [admin] [0]

        Also repairs common LLM mistake:
            type [10] admin [0]
        """

        raw_action = raw_action.strip()

        # First try official WebArena format.
        try:
            action = GUIAction.from_raw(raw_action)

            if action.action_type == ActionTypes.TYPE:
                return action
        except Exception:
            pass

        # Repair missing brackets around text:
        # type [10] admin [0]
        # type [10] password123 [0]
        match = re.fullmatch(
            r"type\s+\[(\d+)\]\s+(.+)\s+\[([01])\]",
            raw_action,
            flags=re.DOTALL,
        )

        if not match:
            return None

        element_id, text, enter_flag = match.groups()
        text = text.strip()

        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]

        repaired_raw = f"type [{element_id}] [{text}] [{enter_flag}]"

        try:
            action = GUIAction.from_raw(repaired_raw)
        except Exception:
            return None

        if action.action_type != ActionTypes.TYPE:
            return None

        return action

    def _parse_json(self, text: str) -> dict:
        text = text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)

            if not match:
                raise ValueError(
                    f"Could not parse action-generator JSON response: {text}"
                )

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise ValueError(
                f"Action-generator response must be a JSON object: {text}"
            )

        return parsed

    def _type_action_key(self, action: GUIAction) -> tuple[str, str] | None:
        """
        Key used to preserve candidate order while allowing the LLM
        to replace dummy text.

        type [element_id] [text] [enter_flag]
        """
        match = re.fullmatch(
            r"type\s+\[(\d+)\]\s+\[(.*)\]\s+\[([01])\]",
            action.raw,
            flags=re.DOTALL,
        )

        if not match:
            return None

        element_id, _text, enter_flag = match.groups()
        return element_id, enter_flag

    def _element_for_action(
        self,
        action: GUIAction,
        state: GUIState,
    ) -> GUIElement | None:
        if action.element_id is None:
            return None

        try:
            element_id = int(action.element_id)
        except (TypeError, ValueError):
            return None

        return state.elements.get(element_id)

    def _format_action_context(
        self,
        element: GUIElement | None,
        state: GUIState,
    ) -> str:
        keywords = (
            self._context_keywords(element, state)
            if element is not None
            else []
        )

        return (
            "context_keywords="
            + json.dumps(keywords, ensure_ascii=False)
        )

    def _context_keywords(
        self,
        element: GUIElement,
        state: GUIState,
        max_keywords: int = 8,
    ) -> list[str]:
        """
        Build a compact, task-independent description of an action target.

        Keywords may come from:
        - surrounding named sections and menus
        - labels immediately preceding structural containers
        - the same structured row/group when available
        - the target element itself

        The executable action is never modified.
        """
        target_label = self._element_text(
            element,
            state,
        )

        surrounding = self._surrounding_context_keywords(
            element,
            state,
        )
        structured = self._structured_context_keywords(
            element,
            state,
        )

        # Keep the surrounding context compact. When it is deep, preserve
        # one broad label and the two nearest labels.
        if len(surrounding) > 3:
            surrounding = [
                surrounding[0],
                *surrounding[-2:],
            ]

        # Reserve space for the target itself.
        keyword_limit_before_target = (
            max_keywords - 1
            if target_label
            else max_keywords
        )

        keywords = self._deduplicate_keywords(
            surrounding + structured
        )[:keyword_limit_before_target]

        if target_label:
            target_key = target_label.casefold()

            if all(
                keyword.casefold() != target_key
                for keyword in keywords
            ):
                keywords.append(target_label)

        if not keywords:
            # A role is useful only as a final fallback for unlabeled
            # controls such as icon-only buttons or empty checkboxes.
            keywords.append(element.role.lower())

        return keywords[:max_keywords]

    def _surrounding_context_keywords(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> list[str]:
        """
        Collect broad-to-local context from the accessibility hierarchy.

        A preceding sibling label is especially important for structures like:

            StaticText 'Reviews'
            menu
                link 'By Customers'
                link 'By Products'

        where 'Reviews' is not an ancestor of the target link.
        """
        ancestors: list[GUIElement] = []
        current = self._parent(element, state)

        while current is not None:
            ancestors.append(current)
            current = self._parent(current, state)

        ancestors.reverse()

        keywords: list[str] = []

        for ancestor in ancestors:
            preceding_label = self._preceding_context_label(
                ancestor,
                state,
            )

            if preceding_label:
                keywords.append(preceding_label)

            ancestor_label = self._own_context_text(ancestor)

            if (
                ancestor_label
                and ancestor.role.lower()
                in {
                    "heading",
                    "region",
                    "navigation",
                    "tab",
                    "tabpanel",
                    "dialog",
                    "form",
                    "group",
                    "fieldset",
                    "menuitem",
                    "treeitem",
                }
            ):
                keywords.append(ancestor_label)

        # Inputs sometimes have a separate label immediately before them.
        if (
            not self._own_context_text(element)
            and element.role.lower()
            in {
                "textbox",
                "searchbox",
                "combobox",
                "spinbutton",
                "checkbox",
                "radio",
                "switch",
                "slider",
            }
        ):
            direct_label = self._preceding_context_label(
                element,
                state,
            )

            if direct_label:
                keywords.append(direct_label)

        return self._deduplicate_keywords(keywords)

    def _structured_context_keywords(
        self,
        element: GUIElement,
        state: GUIState,
        max_items: int = 4,
    ) -> list[str]:
        """
        Add compact context from the same structured row when one exists.

        This is schema-independent: headers and values are read directly from
        the accessibility tree. The output remains a flat keyword list.
        """
        row_roles = {"row", "tablerow"}
        cell_roles = {
            "gridcell",
            "cell",
            "tablecell",
            "rowheader",
            "columnheader",
        }
        table_roles = {"table", "grid", "treegrid"}

        row = self._nearest_ancestor(
            element,
            state,
            row_roles,
        )

        if row is None:
            return []

        target_cell = self._nearest_ancestor(
            element,
            state,
            cell_roles,
        )
        table = self._nearest_ancestor(
            row,
            state,
            table_roles,
        )

        row_cells = self._descendants_with_roles(
            row,
            state,
            cell_roles,
            max_items=20,
        )

        if not row_cells:
            return []

        headers: list[str] = []

        if table is not None:
            table_rows = self._descendants_with_roles(
                table,
                state,
                row_roles,
                max_items=50,
            )

            for possible_header_row in table_rows:
                header_cells = self._descendants_with_roles(
                    possible_header_row,
                    state,
                    {"columnheader"},
                    max_items=20,
                )

                if header_cells:
                    headers = [
                        self._element_text(cell, state)
                        for cell in header_cells
                    ]
                    break

        keywords: list[str] = []

        # Include the target column first when it can be identified.
        if target_cell is not None:
            for index, cell in enumerate(row_cells):
                if cell.element_id != target_cell.element_id:
                    continue

                if index < len(headers) and headers[index]:
                    keywords.append(headers[index])

                break

        # Then include short header/value pairs from the same row.
        for index, cell in enumerate(row_cells):
            value = self._element_text(cell, state)

            if not value:
                continue

            header = (
                headers[index]
                if index < len(headers)
                else ""
            )

            keyword = (
                f"{header}: {value}"
                if header and header.casefold() != value.casefold()
                else value
            )

            cleaned = self._clean_context_keyword(keyword)

            if cleaned:
                keywords.append(cleaned)

            if len(
                self._deduplicate_keywords(keywords)
            ) >= max_items:
                break

        return self._deduplicate_keywords(
            keywords
        )[:max_items]

    def _preceding_context_label(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> str | None:
        parent = self._parent(element, state)

        if parent is None:
            return None

        siblings = list(parent.children_ids)

        try:
            index = siblings.index(element.element_id)
        except ValueError:
            return None

        label_roles = {
            "statictext",
            "heading",
            "label",
            "legend",
            "tab",
            "button",
            "link",
            "menuitem",
            "rowheader",
            "columnheader",
        }

        # Check only a few nearby siblings to avoid pulling unrelated text
        # from distant parts of the page.
        for sibling_id in reversed(
            siblings[max(0, index - 3):index]
        ):
            sibling = state.elements.get(sibling_id)

            if sibling is None:
                continue

            if sibling.role.lower() not in label_roles:
                continue

            label = self._element_text(
                sibling,
                state,
            )

            if label:
                return label

        return None

    def _element_text(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> str:
        """
        Return one concise accessible label.

        Prefer the element's own accessible name. For an unnamed interactive
        control, use the first meaningful descendant label instead of joining
        all descendant text.
        """
        own_text = self._own_context_text(element)

        if own_text:
            return own_text

        for descendant in self._descendants(
            element,
            state,
            max_items=12,
        ):
            descendant_text = self._own_context_text(
                descendant
            )

            if descendant_text:
                return descendant_text

        return ""

    def _own_context_text(
        self,
        element: GUIElement,
    ) -> str:
        return self._clean_context_keyword(
            element.name
        ) or ""

    def _clean_context_keyword(
        self,
        value: str,
        max_chars: int = 120,
    ) -> str | None:
        if not isinstance(value, str):
            return None

        # Remove private-use icon glyphs commonly used by Magento.
        value = re.sub(
            r"[\ue000-\uf8ff]",
            " ",
            value,
        )
        value = re.sub(r"\s+", " ", value).strip(" '\"\t")

        if not value:
            return None

        if value.lower().startswith(
            ("http://", "https://")
        ):
            return None

        normalized = value.casefold()

        noise_fragments = (
            "loading...",
            "the information in this tab has been changed",
            "this tab contains invalid data",
            "please resolve this before saving",
        )

        if any(
            fragment in normalized
            for fragment in noise_fragments
        ):
            return None

        # Large aggregate accessibility names usually repeat the contents of
        # an entire menu or section and would only bloat the prompt.
        if len(value) > max_chars:
            return None

        if not re.search(r"[A-Za-z0-9]", value):
            return None

        return value

    @staticmethod
    def _deduplicate_keywords(
        keywords: list[str],
    ) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()

        for keyword in keywords:
            key = keyword.casefold()

            if key in seen:
                continue

            seen.add(key)
            result.append(keyword)

        return result

    def _nearest_ancestor(
        self,
        element: GUIElement,
        state: GUIState,
        roles: set[str],
    ) -> GUIElement | None:
        current: GUIElement | None = element

        while current is not None:
            if current.role.lower() in roles:
                return current

            current = self._parent(current, state)

        return None

    def _parent(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> GUIElement | None:
        if element.parent_id is None:
            return None

        return state.elements.get(element.parent_id)

    def _descendants(
        self,
        element: GUIElement,
        state: GUIState,
        max_items: int,
    ) -> list[GUIElement]:
        result: list[GUIElement] = []
        pending = list(element.children_ids)

        while pending and len(result) < max_items:
            child_id = pending.pop(0)
            child = state.elements.get(child_id)

            if child is None:
                continue

            result.append(child)
            pending.extend(child.children_ids)

        return result

    def _descendants_with_roles(
        self,
        element: GUIElement,
        state: GUIState,
        roles: set[str],
        max_items: int,
    ) -> list[GUIElement]:
        return [
            descendant
            for descendant in self._descendants(
                element,
                state,
                max_items=max_items * 4,
            )
            if descendant.role.lower() in roles
        ][:max_items]

    def _truncate_observation(
        self,
        observation: str,
    ) -> str:
        max_chars = self.max_current_observation_chars

        if len(observation) <= max_chars:
            return observation

        head_size = max_chars * 2 // 3 
        tail_size = max_chars - head_size

        return (
            observation[:head_size]
            + "\n\n...[middle of observation omitted]...\n\n"
            + observation[-tail_size:]
        )

    @staticmethod
    def _candidate_id(index: int) -> str:
        return f"A{index:04d}"
    
    

ACTIONS_PROMPT = """
Return JSON only using this exact schema but not values:

{
  "keep_candidate_ids": [
    "A0001"
  ],
  "type_rewrites": {
    "A0002": "type [19] [input text] [0]"
  }
}

Meaning:
- keep_candidate_ids is an unordered set of plausible candidate IDs.
- type_rewrites contains replacement text only for TYPE candidates.
- context_keywords compactly describe the action target and its surrounding
  GUI context. Use the keywords together when judging the action.
- Actions with similar visible labels may differ through context_keywords.
- context_keywords are descriptive only. Return the original candidate ID.

Rules:
- Do not rank the selected candidates.
- Candidate IDs must come exactly from the Candidate actions list.
- Candidate IDs use the format A0001, A0002, A0003, and so on.
- Never return accessibility element IDs such as 11, 37, or [11].
- Never return numeric candidate positions.
- For CLICK candidates, add only the candidate ID to keep_candidate_ids.
- Never add CLICK candidates to type_rewrites.
- For TYPE candidates, add the candidate ID to keep_candidate_ids and add
  exactly one entry for the same ID in type_rewrites.
- Never combine click and type into one action.
- A type rewrite must contain exactly:
  type [element_id] [text] [0 or 1]
- For a type rewrite, preserve the original element ID and Enter flag.
- Replace only the dummy text.
- For each selected TYPE candidate, generate the actual text required by the
  current task and page.
- Never output generic placeholder text.
- Never output any of these literal values in TYPE rewrites:
  "dummy", "search text", "text", "query", "input text".
- Use Enter flag 1 only for a search field, otherwise use 0.
- Do not type into a field that already contains the required value.
- Keep actions related to the task, subtasks, or immediate navigation.
- Remove clearly irrelevant actions.
- Remove obvious no-op actions.
- Do not copy schema placeholders.
- Return an empty list only when no candidate can plausibly make progress.
- No markdown.
- No explanation outside JSON.
""".strip()