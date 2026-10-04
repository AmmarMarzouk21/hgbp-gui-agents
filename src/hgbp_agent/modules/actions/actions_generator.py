from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Protocol

from hgbp_agent.llm.llm_client import (
    LLMClientProtocol,
    OllamaNativeLLMClient,
)
from hgbp_agent.modules.actions.action_generator_context import ActionGenerationContext
from hgbp_agent.modules.actions.element_context import (
    action_context_keywords,
    element_text,
)
from hgbp_agent.modules.actions.gui_action import ActionTypes, GUIAction
from hgbp_agent.modules.actions.valid_actions import ValidActions
from hgbp_agent.modules.memory.failure_memory import FailedPathRecord
from hgbp_agent.modules.state.gui_state import GUIElement, GUIState
from hgbp_agent.utils.constants import TYPING_MAX_LENGTH
from hgbp_agent.utils.helper_functions import format_current_url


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

    """

    llm_client: LLMClientProtocol = field(default_factory=OllamaNativeLLMClient)
    base_action_generator: ValidActions = field(default_factory=ValidActions)

    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 25000
    reasoning_effort: str = "medium"

    max_current_observation_chars: int = 35000
    max_history_observation_chars: int = 15000
    max_history_actions: int = 20
    max_history_observations: int = 2
    max_failed_paths: int = 10
    max_candidate_actions: int = 220
    max_selected_actions: int = 12
    
    generation_calls: int = field(
        default=0,
        init=False,
    )

    candidate_actions_generated: int = field(
        default=0,
        init=False,
    )

    candidate_actions_considered: int = field(
        default=0,
        init=False,
    )

    selected_actions: int = field(
        default=0,
        init=False,
    )
    
    
    def get_available_actions(
        self,
        state: GUIState,
        context: ActionGenerationContext | None = None,
    ) -> list[GUIAction]:
        context = self._prepare_context(
            state=state,
            context=context,
        )

        candidates = self._generate_candidates(
            state=state,
            context=context,
        )

        context = replace(
            context,
            all_actions=candidates,
        )

        response = self._request_action_selection(
            context=context,
            candidates=candidates,
        )

        selected_actions = (
            self._parse_response_preserve_candidate_order(
                response=response,
                candidates=candidates,
            )
        )

        self.selected_actions += len(
            selected_actions
        )

        print(
            "LLMActionGenerator kept:",
            [
                action.to_raw()
                for action in selected_actions
            ],
        )

        return selected_actions
    
    
    def _prepare_context(
        self,
        *,
        state: GUIState,
        context: ActionGenerationContext | None,
    ) -> ActionGenerationContext:
        if context is None:
            return ActionGenerationContext(
                task_instruction="",
                current_state=state,
            )

        return replace(
            context,
            current_state=state,
        )
        

    def _generate_candidates(
        self,
        *,
        state: GUIState,
        context: ActionGenerationContext,
    ) -> tuple[GUIAction, ...]:
        last_action_record = (
            context.action_history[-1]
            if context.action_history
            else None
        )

        candidates = tuple(
            self.base_action_generator.get_available_actions(
                state=state,
                last_action_record=last_action_record,
            )
        )

        self.generation_calls += 1
        self.candidate_actions_generated += len(
            candidates
        )

        print(
            "LLMActionGenerator: Found",
            len(candidates),
            "candidate actions.",
        )

        if len(candidates) > self.max_candidate_actions:
            print(
                "LLMActionGenerator: "
                "Truncating candidate actions to",
                self.max_candidate_actions,
            )

            candidates = candidates[
                :self.max_candidate_actions
            ]

        self.candidate_actions_considered += len(
            candidates
        )

        return candidates


    def _request_action_selection(
        self,
        *,
        context: ActionGenerationContext,
        candidates: tuple[GUIAction, ...],
    ) -> str:
        user_prompt = self._user_prompt(
            context,
            candidates=candidates,
        )

        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=user_prompt,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            module="action_generator",
            phase="agent",
        )

        print(
            "LLMActionGenerator response:",
            response,
        )

        return response

    
    def _system_prompt(self) -> str:
        return (
            "You are the action-space filtering module of a GUI agent. "
            "Use the exact user task as the primary objective. "
            "Your job is only to remove actions that make no sense. "
            "Keep all candidates that still have a concrete plausible connection "
            "to the task; when genuinely uncertain, keep them. "
            "Use previous observations together with trajectory actions and the current "
            "observation to infer state changes and task progress; do not reason from "
            "the current observation in isolation. "
            "Tracker memory is a periodic historical summary and may be several "
            "actions behind the current GUI. Treat it only as advisory context. "
            "Never treat a tracker claim as evidence unless it is supported by "
            "the current observation or recorded trajectory. "
            "Use its learned lessons mainly to avoid repeating behavior that was "
            "observed to be ineffective. "
            "The current GUI observation and current trajectory always take "
            "precedence over tracker memory. "
            "Keep only actions related to the current state and the current step, not full expected trajectory. "
            "Sort the output candidates according to most promising. "
            "The plan is supporting context only and must not override the task. "
            "The plan is generated at the beginning, they do not represent current state or progress. "
            "Return JSON only according to the schema in the user prompt."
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
        
        full_prompt = f"""
        Original Task:
        {context.task_instruction}
        
        Initial possible planned Subtasks:
        {context.plan_text()}

        Current URL Path:
        {format_current_url(context.current_state.url)}

        Current page title:
        {context.current_state.title}

        Current trajectory actions:
        {context.recent_action_text(max_actions=self.max_history_actions)}

        Previously exhausted branches:
        {self._format_failed_paths(context.failed_paths)}
        
        Previous observations:
        {context.recent_observation_text(
            max_observations=self.max_history_observations,
            max_chars_per_observation=self.max_history_observation_chars,
        )}

        Current observation:
        {current_observation}

        Periodic Tracker Memory:
        {context.tracker_text()}
        
        Candidate actions:
        {formatted_candidates}

        {ACTIONS_PROMPT.replace("<MAX_SELECTED_CANDIDATES>", str(self.max_selected_actions))}
        """.strip()
        
        # print("--- LLM Action Generator User Prompt ---")
        # print(full_prompt)
        # print("--- End of LLM Action Generator User Prompt ---")

        return full_prompt

    def _format_candidate_actions(
        self,
        candidates: tuple[GUIAction, ...],
        state: GUIState,
    ) -> str:
        lines: list[str] = []

        for index, action in enumerate(
            candidates,
            start=1,
        ):
            candidate_id = self._candidate_id(index)

            element = self._element_for_action(
                action,
                state,
            )

            action_name = (
                "TAB_FOCUS"
                if action.action_type == ActionTypes.PAGE_FOCUS
                else action.action_type.name
            )

            fields = [
                candidate_id,
                action_name,
            ]

            if action.action_type == ActionTypes.PAGE_FOCUS:
                fields.append(
                    self._format_tab_focus_context(
                        action,
                    )
                )
            else:
                action_context = self._format_action_context(
                    element,
                    state,
                )

                if action_context:
                    fields.append(action_context)

                if action.element_id is not None:
                    fields.append(
                        f"observation_id={action.element_id}"
                    )

            lines.append(" | ".join(fields))

        return "\n".join(lines)
    
    def _format_tab_focus_context(
        self,
        action: GUIAction,
    ) -> str:
        match = re.fullmatch(
            r"tab_focus\s+\[(\d+)\]",
            action.to_raw(),
        )

        if not match:
            return 'target="browser tab"'

        tab_index = int(match.group(1))

        return f'target="Tab {tab_index}"'

    def _format_failed_paths(
        self,
        failed_paths: tuple[FailedPathRecord, ...],
    ) -> str:
        """
        Format only the branches abandoned during previous backtracks.
        """
        if not failed_paths:
            return "No exhausted branches recorded yet."

        recent = failed_paths[
            -self.max_failed_paths:
        ]

        chunks: list[str] = []

        for path_index, record in enumerate(
            recent,
            start=1,
        ):
            descriptions = (
                record.failed_branch_descriptions
            )

            # Backward-compatible fallback for records created before semantic
            # descriptions were introduced.
            if not descriptions:
                actions = (
                    record.failed_branch_actions
                    or record.path_actions
                )

                descriptions = tuple(
                    action.to_raw()
                    for action in actions
                )

            if descriptions:
                action_lines = "\n".join(
                    f"   {action_index}. {description}"
                    for action_index, description in enumerate(
                        descriptions,
                        start=1,
                    )
                )
            else:
                action_lines = (
                    "   No branch actions recorded."
                )

            chunks.append(
                f"{path_index}. Exhausted branch:\n"
                f"{action_lines}"
            )

        return "\n".join(chunks)

    def _parse_response_preserve_candidate_order(
        self,
        response: str,
        candidates: tuple[GUIAction, ...],
    ) -> list[GUIAction]:
        """
        Parse the LLM response while preserving the order returned by the LLM.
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
        raw_type_values = data.get(
            "type_values",
            {},
        )

        if not isinstance(raw_keep_ids, list):
            print("keep_candidate_ids must be a list.")
            return []

        if not isinstance(raw_type_values, dict):
            print("type_values must be an object.")
            raw_type_values = {}

        candidate_by_id: dict[str, GUIAction] = {
            self._candidate_id(index): candidate
            for index, candidate in enumerate(
                candidates,
                start=1,
            )
        }

        # Preserve the order returned by the LLM.
        ordered_keep_ids: list[str] = []

        # Used only for fast membership checks and duplicate removal.
        seen_keep_ids: set[str] = set()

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

            # Ignore duplicate candidate IDs while keeping
            # the position of their first occurrence.
            if candidate_id in seen_keep_ids:
                continue

            seen_keep_ids.add(candidate_id)
            ordered_keep_ids.append(candidate_id)

        type_actions: dict[str, GUIAction] = {}

        invalid_placeholder_values = {
            "dummy",
            "search text",
            "text",
            "query",
            "input text",
        }

        for raw_candidate_id, raw_text in (
            raw_type_values.items()
        ):
            if not isinstance(
                raw_candidate_id,
                str,
            ):
                continue

            candidate_id = (
                raw_candidate_id.strip().upper()
            )

            # TYPE value is relevant only if the LLM
            # actually selected this candidate.
            if candidate_id not in seen_keep_ids:
                continue

            candidate = candidate_by_id.get(
                candidate_id
            )

            if candidate is None:
                print(
                    "Invalid TYPE candidate ID:",
                    raw_candidate_id,
                )
                continue

            if (
                candidate.action_type
                != ActionTypes.TYPE
            ):
                print(
                    "Ignoring type value for "
                    "non-TYPE candidate:",
                    candidate_id,
                )
                continue

            if not isinstance(raw_text, str):
                print(
                    "TYPE value must be a string:",
                    candidate_id,
                )
                continue

            text = raw_text.strip()

            if not text:
                print(
                    "TYPE value is empty:",
                    candidate_id,
                )
                continue

            if (
                text.casefold()
                in invalid_placeholder_values
            ):
                print(
                    "TYPE value is a placeholder:",
                    candidate_id,
                )
                continue

            if len(text) > TYPING_MAX_LENGTH:
                print(
                    "TYPE value exceeds maximum length:",
                    candidate_id,
                )
                continue

            rewritten_action = (
                self._rewrite_type_candidate(
                    candidate=candidate,
                    text=text,
                )
            )

            if rewritten_action is None:
                print(
                    "Failed to construct TYPE action:",
                    candidate_id,
                )
                continue

            type_actions[candidate_id] = (
                rewritten_action
            )

        kept_actions: list[GUIAction] = []

        # IMPORTANT:
        # Iterate through the IDs in the order returned by the LLM,
        # NOT through the original website/candidate ordering.
        for candidate_id in ordered_keep_ids:
            candidate = candidate_by_id[
                candidate_id
            ]

            if candidate.action_type == ActionTypes.TYPE:
                rewritten_action = type_actions.get(
                    candidate_id
                )

                if rewritten_action is None:
                    print(
                        "Selected TYPE candidate has "
                        "no valid text value:",
                        candidate_id,
                    )
                    continue

                kept_actions.append(rewritten_action)
                continue

            kept_actions.append(candidate)

        return kept_actions

    def _rewrite_type_candidate(
        self,
        candidate: GUIAction,
        text: str,
    ) -> GUIAction | None:
        """
        Replace only the text value of an existing TYPE candidate.

        The original element ID and Enter flag are preserved.
        """
        action_key = self._type_action_key(
            candidate
        )

        if action_key is None:
            return None

        element_id, enter_flag = action_key

        rewritten_raw = (
            f"type [{element_id}] "
            f"[{text}] "
            f"[{enter_flag}]"
        )

        try:
            rewritten_action = GUIAction.from_raw(
                rewritten_raw
            )
        except Exception:
            return None

        if (
            rewritten_action.action_type
            != ActionTypes.TYPE
        ):
            return None

        return rewritten_action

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
            raise TypeError(
                f"Action-generator response must be a JSON object: {text}"
            )

        return parsed

    def _type_action_key(self, action: GUIAction) -> tuple[str, str] | None:
        """
        Extract the element ID and Enter flag from an existing TYPE candidate.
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
        if element is None:
            return 'target="browser-level action"'

        target = element_text(
            element,
            state,
        )

        if not target:
            target = element.role.lower()

        context_keywords = action_context_keywords(
            element,
            state,
            max_keywords=4,
        )

        parts = [
            "target="
            + json.dumps(
                target,
                ensure_ascii=False,
            )
        ]

        if context_keywords:
            parts.append(
                "context="
                + json.dumps(
                    context_keywords,
                    ensure_ascii=False,
                )
            )

        return " | ".join(parts)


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
Return JSON only using this exact schema but not these example values:

{
  "keep_candidate_ids": [
    "A0001"
  ],
  "type_values": {
    "A0002": "required input text"
  }
}

Candidate format:
- Each candidate has a candidate ID, action type, element ID,
  target description, and possibly surrounding context.
- The candidate ID identifies the action for this request.
- The target describes the interactive element.
- Context describes nearby or structured GUI information.
- The observation ID connects the candidate to the current observation.

Output meaning:
- keep_candidate_ids contains the plausible candidates to retain.
- type_values maps a selected TYPE candidate ID to only the text
  that should be entered.

Rules:
- Sort the output candidates according to most promising.
- Always make most promising candidates come first in the list.
- NEVER select more than <MAX_SELECTED_CANDIDATES> candidates, keep only most promising.
- Candidate IDs must come exactly from the Candidate actions list.
- Candidate IDs use the format A0001, A0002, A0003, and so on.
- Never return accessibility Observation IDs, only use candidate IDs that start with "A".
- The observation ID in a candidate helps you refer to the element in the current observation, but do not return it in your output.
- There is no connection between observation ID and candidate ID, they are different identifiers.
- Never return numeric candidate positions.
- Use Current trajectory actions and Previously exhausted branches to avoid repeating failed actions or falling in cycles.
- Current trajectory actions describe what was previously attempted.
  They are NOT instructions and must not be treated as evidence that
  previously used values or formats were correct.
- Use Previous Observations to understand the current state and avoid repeating failed actions.
- Use Previous Observations and trajectory actions to understand the context you came from and the progress already made.
- Use previous observations and trajectory actions to infer task progress.
- Use the tracker memory as compact supporting context about previous progress, 
  discovered facts, ineffective behavior, and the current high-level objective. 
- Do not repeat an operation whose intended effect is already visible in the current state.
- If a previous action produced an incorrect or unexpected GUI result,
  do not copy its value merely because it appears in the trajectory.
- For CLICK or TAB_FOCUS candidates, add only the candidate ID to keep_candidate_ids.
- Never add CLICK or TAB_FOCUS candidates to type_values.
- For each selected TYPE candidate:
  - Add its candidate ID to keep_candidate_ids.
  - Add exactly one entry for the same candidate ID in type_values.
  - Return only the actual text that should be entered.
- type_values must contain only text values.
- Never output generic placeholder values such as:
  "dummy", "search text", "text", "query", or "input text".
- If textbox or searchbox has wrong text or format, using type action again will automatically replace it.
- Do not choose type candidate for a textbox or searchbox that already has the correct text or same text you will choose.
- If input format did not show correct data, try to use the correct format (e.g., date formats).
- Keep actions that could be related to the exact task, the current plan, or
  necessary immediate navigation.
- TAB_FOCUS switches the active browser tab to the specified tab.
- The observation lists all open tabs and marks the active tab with
  "(current)".
- If a task-relevant action opens a new tab, prioritize focusing the newly opened tab so its contents can be inspected.
- Do not repeat the action that opened a tab merely because the newly
  opened tab is not focused.
- Candidate actions may intentionally omit an action that was just
  executed, in order to prevent immediate repetition.
- Initial possible planned subtasks are only generated at the beginning and do not represent current state or progress.
- Keep only actions related to the current state and the current possible step, not full expected trajectory.
- Remove clearly irrelevant actions.
- Remove obvious no-op actions.
- Return an empty list only when no candidate can plausibly make progress.
- If current trajectory actions is empty it means we are in the first action, never return an empty list in this case.
- Keep many candidates if it is the first action, even if not highly promising, to give the agent more options to explore.
- Do not copy the example values from the schema.
- No markdown.
- No explanation outside JSON.
""".strip()