from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from online_dfs_agent.modules.llm.llm_client import (
    LLMClientProtocol,
    OpenAICompatibleLLMClient,
)

if TYPE_CHECKING:
    from online_dfs_agent.modules.completion.completion_context import CompletionContext


@dataclass(frozen=True)
class CompletionResult:
    is_complete: bool
    confidence: float
    reason: str

    final_answer: str | None = None

    completed_substeps: tuple[str, ...] = field(
        default_factory=tuple
    )
    missing_requirements: tuple[str, ...] = field(
        default_factory=tuple
    )
    
    @property
    def is_goal(self) -> bool:
        return self.is_complete


class CompletionDetectorProtocol(Protocol):
    def detect(self, context: CompletionContext) -> CompletionResult:
        ...


@dataclass
class MockCompletionDetector:
    """
    Temporary detector for testing DFS without LLM.
    """

    always_complete: bool = False

    def detect(self, context: CompletionContext) -> CompletionResult:
        return CompletionResult(
            is_complete=self.always_complete,
            confidence=1.0,
            reason="mock completion detector",
        )


@dataclass
class LLMCompletionDetector:
    """
    LLM-based task completion detector.

    It judges whether the current GUI state satisfies the original task.
    It should be conservative:
        - complete only when the task is clearly done
        - incomplete when unsure
    """

    llm_client: LLMClientProtocol = field(default_factory=OpenAICompatibleLLMClient)
    temperature: float = 0.0
    max_tokens: int = 512

    max_current_observation_chars: int = 25000
    # max_history_actions: int = 10
    max_history_observations: int = 1

    def detect(self, context: CompletionContext) -> CompletionResult:
        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(context),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        return self._parse_response(response)

    def _system_prompt(self) -> str:
        return (
            "You are the completion detector of a WebArena GUI agent. "
            "Your job is to decide whether the user's task is already completed. "
            "Be conservative: only return complete=true if the task is clearly satisfied. "
            "If the current state is a login page, intermediate form, error page, search results page, "
            "or anything that still requires action, return complete=false. "
            "Return JSON only."
        )

    def _user_prompt(self, context: CompletionContext) -> str:
        current_observation = context.current_state.observation_text[
            -self.max_current_observation_chars :
        ]

        return f"""
        Task:
        {context.task_instruction}

        High-level plan:
        {context.plan_text()}

        Last Completion Detector Result:
        {context.last_completion_result_text()}

        Recent observations:
        {context.recent_observation_text(
            max_observations=self.max_history_observations
        )}

        Current URL:
        {context.current_state.url}

        Current page title:
        {context.current_state.title}

        Current observation:
        {current_observation}

        {COMPLETION_DETECTOR_PROMPT}
        """.strip()

    def _parse_response(
        self,
        response: str,
    ) -> CompletionResult:
        data = self._parse_json(response)

        is_complete = bool(
            data.get("is_complete", False)
        )
        confidence = self._parse_confidence(
            data.get("confidence", 0.0)
        )
        reason = str(
            data.get("reason", "")
        ).strip()

        final_answer: str | None = None
        raw_final_answer = data.get("final_answer")

        if is_complete and isinstance(raw_final_answer, str):
            cleaned_answer = raw_final_answer.strip()

            if cleaned_answer:
                final_answer = cleaned_answer

        completed_substeps = self._parse_string_list(
            data.get("completed_substeps", [])
        )
        missing_requirements = self._parse_string_list(
            data.get("missing_requirements", [])
        )

        return CompletionResult(
            is_complete=is_complete,
            confidence=confidence,
            reason=reason,
            final_answer=final_answer,
            completed_substeps=tuple(completed_substeps),
            missing_requirements=tuple(missing_requirements),
        )

    def _parse_json(self, text: str) -> dict:
        text = text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)

            if not match:
                raise ValueError(f"Could not parse completion JSON response: {text}")

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise ValueError(f"Completion response must be a JSON object: {text}")

        return parsed

    def _parse_confidence(self, value: object) -> float:
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0

        return max(0.0, min(1.0, confidence))

    def _parse_string_list(self, value: object) -> list[str]:
        if not isinstance(value, list):
            return []

        result: list[str] = []

        for item in value:
            if not isinstance(item, str):
                continue

            item = item.strip()

            if item:
                result.append(item)

        return result
    
    

COMPLETION_DETECTOR_PROMPT = """
Decide whether the task is completed.

Return JSON only using this exact schema:
{{
    "is_complete": true,
    "confidence": 0.0,
    "reason": "short reason",
    "final_answer": "exact answer copied from the current page, or null",
    "completed_substeps": ["substep that appears completed"],
    "missing_requirements": ["what is still missing"]
}}

Rules:
- Use true only if the task is clearly completed.
- For information-retrieval tasks, final_answer must contain the exact answer.
- Copy final_answer from visible evidence in the current observation.
- Do not guess or infer an answer that is not visible.
- If the task is incomplete, final_answer must be null.
- For pure action tasks, final_answer may be null.
- Use false if more GUI actions are likely needed.
- Use false if you are unsure.
- confidence must be between 0 and 1.
- No markdown.
- No explanation outside JSON.
"""