from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Protocol

from online_dfs_agent.modules.actions.gui_action import ActionGenerationContext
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

    max_current_observation_chars: int = 4000
    max_history_actions: int = 10
    max_history_observations: int = 2
    max_failed_paths: int = 5

    def get_available_actions(
        self,
        state: GUIState,
        context: ActionGenerationContext | None = None,
    ) -> list[GUIAction]:
        all_actions = tuple(self.base_action_generator.get_available_actions(state))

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


        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(context, all_actions=all_actions),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        kept_actions = self._parse_response_preserve_candidate_order(
            response=response,
            candidates=all_actions,
        )

        if kept_actions:
            return kept_actions

        # Fail open, not fail closed.
        # If the LLM response is broken, keep the deterministic candidates.
        return list(candidates)

    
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
        current_observation = context.current_state.observation_text[
            -self.max_current_observation_chars:
        ]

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

        Return JSON only using this exact schema:
        {{
        "keep_actions": [
            "click [32]",
            "type [10] [admin] [1]"
        ],
        "filtered_out": [
            {{
            "raw": "click [99]",
            "reason": "static layout element unrelated to any interaction"
            }}
        ]
        }}

        Rules:
        - Treat keep_actions as a SET, not an ordered list.
        - The program will preserve the original candidate order.
        - Keep every action that is even mildly plausible.
        - Remove only actions that clearly make no sense.
        - Do not remove an action just because another action looks better.
        - Do not remove exploratory actions that may reveal needed information.
        - Do not output stop, go_back, or go_forward.
        - For type actions, you should replace dummy text with task-specific text.
        - Type action format must stay: type [element_id] [text] [0 or 1].
        - Type text length must be <= {TYPING_MAX_LENGTH}.
        - No markdown.
        - No explanation outside JSON.
        """.strip()

    def _format_candidate_actions(
        self,
        candidates: tuple[GUIAction, ...],
        state: GUIState,
    ) -> str:
        lines: list[str] = []

        for index, action in enumerate(candidates, start=1):
            element = self._element_for_action(action, state)
            lines.append(
                f"{index}. {action.to_raw()} | "
                f"type={action.action_type.name} | "
                f"{self._format_element(element)}"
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
        actions: tuple[GUIAction, ...],
    ) -> list[GUIAction]:
        try:
            data = self._parse_json(response)
        except ValueError:
            return []

        raw_keep_actions = data.get("keep_actions", [])

        if not isinstance(raw_keep_actions, list):
            return []

        keep_exact_raw: set[str] = set()
        keep_type_by_key: dict[tuple[str, str], GUIAction] = {}

        for item in raw_keep_actions:
            if not isinstance(item, str):
                continue

            raw = item.strip()

            if not raw:
                continue

            try:
                action = GUIAction.from_raw(raw)
            except Exception:
                continue

            if action.action_type == ActionTypes.TYPE:
                key = self._type_action_key(action)

                if key is None:
                    continue

                if action.text is None:
                    continue

                if len(action.text) > TYPING_MAX_LENGTH:
                    continue

                keep_type_by_key[key] = action
                continue

            keep_exact_raw.add(action.raw)

        kept: list[GUIAction] = []
        seen: set[str] = set()

        for action in actions:
            action_to_keep: GUIAction | None = None

            if action.raw in keep_exact_raw:
                action_to_keep = action

            elif action.action_type == ActionTypes.TYPE:
                key = self._type_action_key(action)

                if key is not None and key in keep_type_by_key:
                    action_to_keep = keep_type_by_key[key]

            if action_to_keep is None:
                continue

            if action_to_keep.raw in seen:
                continue

            kept.append(action_to_keep)
            seen.add(action_to_keep.raw)

        return kept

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

    def _format_element(self, element: GUIElement | None) -> str:
        if element is None:
            return "element=None"

        return (
            f"element_id={element.element_id}; "
            f"role={element.role}; "
            f"name={element.name!r}; "
            f"parent_id={element.parent_id}; "
            f"children={element.children_ids}"
        )
