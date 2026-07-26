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

    max_current_observation_chars: int = 35000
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
            "You are the completion judge of a GUI agent. "
            "Decide whether the original user task has already been satisfied "
            "using evidence from the observed GUI states. "
            "A task is complete when no additional GUI interaction is required "
            "to fulfill the user's request. "
            "Reasoning operations such as summarizing, comparing, counting, "
            "classifying, or combining visible facts do not require another GUI action; "
            "perform those operations yourself. "
            "The high-level plan is advisory and is not a mandatory checklist. "
            "Judge completion from the original main task, not merely from whether every "
            "plan step appears completed. "
            "Do not decide based only on the page type. A search-results page, table, "
            "details page, confirmation page, or form may or may not satisfy the task. "
            "Use only directly observed evidence and do not invent unsupported facts. "
            "Return JSON only."
        )

    def _user_prompt(self, context: CompletionContext) -> str:
        current_observation = context.current_state.observation_text[
            :self.max_current_observation_chars
        ]

        return f"""
        Main Task:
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

        raw_is_complete = data.get("is_complete")

        if not isinstance(raw_is_complete, bool):
            raise ValueError(
                "Completion response field 'is_complete' "
                "must be a JSON boolean."
            )

        is_complete = raw_is_complete
        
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
Determine whether the original user task is already satisfied.

Completion principle:
- Return is_complete=true when the available observed evidence is sufficient
  to fulfill the original main task and no further GUI interaction is necessary.
- Return is_complete=false when a required fact, result, confirmation, or
  action outcome is still missing.
- Do not require an additional GUI action merely to analyze, summarize,
  compare, count, classify, or combine information that is already visible.
  Perform that reasoning yourself.

Evidence rules:
- Treat the current observation as the primary evidence.
- Recent observations may support completion only when they contain directly
  observed information relevant to the same task.
- Action history alone does not prove that an action succeeded.
- A clicked button is not evidence of success unless the resulting GUI state
  shows the expected outcome.
- Do not guess facts that are not supported by the observations.
- Do not treat the absence of an item from one visible page, filtered view,
  or partial result list as proof that the item does not exist.
- Do not mark a task incomplete only because the current page is a search
  results page, table, details page, form, or confirmation page. Inspect
  whether the required evidence or outcome is present.

Task-type rules:
- Information task:
  Complete when enough evidence is available to answer the user's question.
  Produce a concise answer grounded in that evidence.
- Summary, comparison, or analysis task:
  Complete when the necessary source information is visible or was directly
  observed. Perform the requested reasoning in final_answer.
- Navigation task:
  Complete when the requested destination, item, or section is visibly reached.
- Action task:
  Complete only when the GUI shows evidence that the requested action succeeded.
- Creation or modification task:
  Complete only when the resulting state or success confirmation verifies the
  requested change.
- Hybrid task:
  Complete only when both the requested GUI action and the requested information
  are satisfied.

Plan rules:
- The plan is guidance, not the definition of success.
- The original task has priority over the plan.
- Do not require every plan step when the original task is already satisfied.
- A remaining plan step such as "analyze", "summarize", "compare", or "return
  the answer" is not a reason to continue browsing when sufficient evidence
  is already available.

Final-answer rules:
- For information, summary, comparison, analysis, and hybrid tasks,
  final_answer must directly answer the original task.
- final_answer may synthesize or paraphrase observed evidence.
- When the user requests an exact value, name, status, or text, preserve the
  exact visible information.
- For a pure GUI action task, final_answer may be null.
- When is_complete=false, final_answer must be null.
- When is_complete=true, missing_requirements must be empty.
- missing_requirements must describe concrete missing evidence or outcomes.
  Do not say that "analysis" or "a summary" is missing when you can perform it
  from the available evidence.

Return JSON only using this exact schema:
{
    "is_complete": true,
    "confidence": 0.0,
    "reason": "short evidence-based reason",
    "final_answer": "grounded answer, or null",
    "completed_substeps": ["completed high-level outcome"],
    "missing_requirements": ["concrete missing requirement"]
}

Additional rules:
- confidence must be between 0 and 1.
- Use JSON booleans true and false, not strings.
- No markdown.
- No explanation outside JSON.
"""