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

    max_current_observation_chars: int = 25000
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
        print("LLMActionGenerator: Candidate actions:", [action.to_raw() for action in all_actions])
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
        {self._format_candidate_actions(candidates, context.current_state)}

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
                f"{self._format_element(element, state)}"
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
        Parse the LLM response while preserving the original candidate order.

        There is no hard limit on the number of retained actions.

        CLICK candidates:
            Kept unchanged when their candidate ID is selected.

        TYPE candidates:
            Kept only when the LLM supplies a valid rewrite for the same
            candidate ID, element ID, and Enter flag.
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
            print(
                "keep_candidate_ids must be a list."
            )
            return []

        if not isinstance(raw_type_rewrites, dict):
            print(
                "type_rewrites must be an object."
            )
            raw_type_rewrites = {}

        candidate_by_id: dict[str, GUIAction] = {
            self._candidate_id(index): candidate
            for index, candidate in enumerate(
                candidates,
                start=1,
            )
        }

        # Validate the selected candidate IDs.
        # A set also removes duplicate IDs returned by the model.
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

        # Validate rewritten TYPE actions.
        type_rewrites: dict[str, GUIAction] = {}

        for raw_candidate_id, raw_action in raw_type_rewrites.items():
            if not isinstance(raw_candidate_id, str):
                continue

            candidate_id = raw_candidate_id.strip().upper()

            # Ignore rewrites for candidates the model did not keep.
            if candidate_id not in keep_ids:
                continue

            candidate = candidate_by_id.get(candidate_id)

            if candidate is None:
                print(
                    "Invalid type rewrite candidate ID:",
                    raw_candidate_id,
                )
                continue

            # Only TYPE candidates may have type rewrites.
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

            # The rewrite may replace only the dummy text.
            # It must preserve the element ID and Enter flag.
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

            type_rewrites[candidate_id] = (
                rewritten_action
            )

        kept_actions: list[GUIAction] = []

        # Iterate over candidates, not the LLM response.
        # This preserves the original candidate ordering.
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

                # Do not return a TYPE action containing dummy text.
                if rewritten_action is None:
                    print(
                        "Selected TYPE candidate has no valid rewrite:",
                        candidate_id,
                    )
                    continue

                kept_actions.append(rewritten_action)
                continue

            # CLICK and other non-TYPE candidates are retained unchanged.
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

    def _format_element(
        self,
        element: GUIElement | None,
        state: GUIState | None = None,
    ) -> str:
        if element is None:
            return "element=None"

        child_descriptions: list[str] = []

        if state is not None:
            for child_id in element.children_ids:
                child = state.elements.get(child_id)

                if child is None:
                    continue

                child_descriptions.append(
                    f"[{child.element_id}] role={child.role} name={child.name!r}"
                )

        children_text = "; ".join(child_descriptions) or "none"

        return (
            f"element_id={element.element_id}; "
            f"role={element.role}; "
            f"name={element.name!r}; "
            f"parent_id={element.parent_id}; "
            f"children_ids={element.children_ids}; "
            f"children={children_text}"
        )


    def _truncate_observation(
        self,
        observation: str,
    ) -> str:
        max_chars = self.max_current_observation_chars

        if len(observation) <= max_chars:
            return observation

        head_size = max_chars // 2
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