from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from hgbp_agent.llm.llm_client import LLMClientProtocol, OllamaNativeLLMClient
from hgbp_agent.utils.helper_functions import format_current_url

if TYPE_CHECKING:
    from hgbp_agent.modules.completion.completion_context import (
        CompletionContext,
    )


@dataclass(frozen=True)
class CompletionResult:
    """
    Independent judgment of whether the original task is satisfied.
    """

    is_complete: bool
    completion_confidence: float
    reason: str
    final_answer: str | None = None

    @property
    def is_goal(self) -> bool:
        return self.is_complete


class CompletionDetectorProtocol(Protocol):
    def detect(
        self,
        context: CompletionContext,
    ) -> CompletionResult: ...


@dataclass
class MockCompletionDetector:
    """
    Temporary detector for controller tests without an LLM.
    """

    always_complete: bool = False

    def detect(
        self,
        context: CompletionContext,
    ) -> CompletionResult:
        return CompletionResult(
            is_complete=self.always_complete,
            completion_confidence=1.0,
            reason="mock completion detector",
            final_answer=("The task is complete." if self.always_complete else None),
        )


@dataclass
class LLMCompletionDetector:
    """
    Judge whether the original task is satisfied.

    The original task and observed GUI evidence remain the primary
    completion criteria. The initial plan is included only as supporting
    context and must not redefine task success.
    """

    llm_client: LLMClientProtocol = field(default_factory=OllamaNativeLLMClient)
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 12500
    reasoning_effort: str = "medium"

    max_current_observation_chars: int = 35000
    max_previous_observation_chars: int = 12000
    max_history_actions: int = 10

    def detect(
        self,
        context: CompletionContext,
    ) -> CompletionResult:
        system_prompt = self._system_prompt()
        user_prompt = self._user_prompt(context)

        attempt_configs = [
            (self.reasoning_effort, self.temperature, self.max_tokens),
            (self.reasoning_effort, 0.2, 25000),
            ("low", self.temperature, self.max_tokens),
        ]

        for attempt, (reasoning_effort, temperature, max_tokens) in enumerate(
            attempt_configs, start=1
        ):
            try:
                response = self.llm_client.chat(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=self.top_p,
                    reasoning_effort=reasoning_effort,
                    module="completion_detector",
                    phase="agent",
                )

                return self._parse_response(response)

            except Exception as exc:
                print(
                    f"Completion Detector: Attempt {attempt}/3 "
                    f"failed (temperature={temperature}, "
                    f"reasoning={reasoning_effort}, "
                    f"max_tokens={max_tokens}): "
                    f"{type(exc).__name__}: {str(exc)[:500]}",
                    flush=True,
                )

        print(
            "Completion Detector: All three attempts failed. "
            "Returning incomplete and continuing DFS.",
            flush=True,
        )

        return CompletionResult(
            is_complete=False,
            completion_confidence=0.0,
            reason="Completion detection failed after three attempts.",
            final_answer=None,
        )


    def _system_prompt(self) -> str:
        return (
            "You are the independent completion judge of a GUI agent. "
            "Judge whether the exact original user task has been "
            "satisfied by directly observed GUI evidence and recent trajectory actions. "
            "Do not declare success merely because a related page, entity, "
            "table, or partial result is visible. "
            "A task is complete only when no further GUI interaction is "
            "required to answer or fulfill the exact request. "
            "You may summarize, compare, count, classify, or combine facts "
            "that are already observed. "
            "Never invent unsupported facts. "
            "When uncertain, return incomplete. "
            "Return JSON only."
        )

    def _user_prompt(
        self,
        context: CompletionContext,
    ) -> str:
        current_observation = self._truncate_observation(
            context.current_state.observation_text,
            self.max_current_observation_chars,
        )
        previous_observation = self._previous_distinct_observation(context)

        full_prompt = textwrap.dedent(f"""
            Original Main task:
            {context.task_instruction}
            
            Initial possible planned Subtasks:
            {context.plan_text()}

            Current URL Path:
            {format_current_url(context.current_state.url)}

            Current page title:
            {context.current_state.title}
            
            Recent trajectory actions:
             {context.recent_action_text(
                max_actions=self.max_history_actions
            )}

            Previous distinct observation:
            {previous_observation}

            Current observation:
            {current_observation}

            {COMPLETION_DETECTOR_PROMPT}
            """).strip()

        # print("--- Completion Detector User Prompt ---")
        # print(full_prompt)
        # print("--- End of Completion Detector User Prompt ---")

        return full_prompt

    def _previous_distinct_observation(
        self,
        context: CompletionContext,
    ) -> str:
        current = context.current_state.observation_text.strip()

        for observation in reversed(context.observation_history):
            candidate = observation.strip()

            if not candidate or candidate == current:
                continue

            return self._truncate_observation(
                candidate,
                self.max_previous_observation_chars,
            )

        return "No distinct previous observation available."

    @staticmethod
    def _truncate_observation(
        observation: str,
        max_chars: int,
    ) -> str:
        observation = observation.strip()

        if len(observation) <= max_chars:
            return observation

        head_size = max_chars * 2 // 3
        tail_size = max_chars - head_size

        return (
            observation[:head_size]
            + "\n\n...[middle of observation omitted]...\n\n"
            + observation[-tail_size:]
        )

    def _parse_response(
        self,
        response: str,
    ) -> CompletionResult:
        data = self._parse_json(response)

        raw_is_complete = data.get("is_complete")

        if not isinstance(raw_is_complete, bool):
            raise TypeError(
                "Completion response field 'is_complete' " "must be a JSON boolean."
            )

        confidence = self._parse_confidence(data.get("completion_confidence", 0.0))
        reason = self._clean_string(data.get("reason"))
        raw_final_answer = self._clean_string(data.get("final_answer"))

        if not raw_is_complete:
            return CompletionResult(
                is_complete=False,
                completion_confidence=confidence,
                reason=(
                    reason
                    or "The observed GUI evidence is not yet "
                    "sufficient for the original task."
                ),
                final_answer=None,
            )

        # Every successful judgment must produce something usable by the
        # pipeline. For action tasks this may be a brief grounded confirmation.
        if not raw_final_answer:
            return CompletionResult(
                is_complete=False,
                completion_confidence=0.0,
                reason=(
                    "Completion was claimed without a non-empty "
                    "final_answer that answers or confirms the "
                    "original task."
                ),
                final_answer=None,
            )

        return CompletionResult(
            is_complete=True,
            completion_confidence=confidence,
            reason=(
                reason or "The observed GUI evidence satisfies the " "original task."
            ),
            final_answer=raw_final_answer,
        )

    def _parse_json(
        self,
        text: str,
    ) -> dict:
        text = text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(
                r"\{.*\}",
                text,
                flags=re.DOTALL,
            )

            if not match:
                raise ValueError("Could not parse completion JSON response: " f"{text}")

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise TypeError("Completion response must be a JSON object: " f"{text}")

        return parsed

    @staticmethod
    def _parse_confidence(
        value: object,
    ) -> float:
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0

        return max(0.0, min(1.0, confidence))

    @staticmethod
    def _clean_string(
        value: object,
    ) -> str | None:
        if value is None:
            return None

        if isinstance(value, str):
            cleaned = re.sub(
                r"\s+",
                " ",
                value,
            ).strip()

            return cleaned or None

        if isinstance(
            value,
            (dict, list),
        ):
            return json.dumps(
                value,
                ensure_ascii=False,
            )

        return str(value).strip() or None


COMPLETION_DETECTOR_PROMPT = """
Determine whether the exact original task is already satisfied.

Definitions:
- completion_confidence estimates how certain you are that the exact task is
  already fully complete based on the visible GUI evidence.
- completion_confidence=1.0 means the task is certainly complete and no
  further GUI interaction is required.
- completion_confidence=0.0 means the task is certainly not complete.

Rules:
- The current observation is the primary evidence.
- Use the previous distinct observation and recent trajectory actions as
  supporting context for interpreting the current GUI state.
- Recent trajectory actions describe actions that were actually executed on
  the current DFS path. Use them to understand what interaction produced the
  current observation.
- An executed action is NOT by itself proof that its intended effect
  succeeded. The resulting GUI state must still provide sufficient evidence.
- GUI evidence alone might not be sufficient, trajectory actions should also confirm
  whether the intended effect of an action was actually applied.
- Do not use the action history to invent outcomes that are absent from the
  observations.
- A related page, general product list, dashboard, search result, or entity
  mention is not sufficient unless it provides the exact requested evidence
  or visibly confirms the requested outcome.
- Do not treat absence from a partial list or current page as proof that an
  item does not exist.
- For an information, summary, comparison, counting, or analysis task:
  return complete when the observed information is sufficient to answer the
  exact request, including any required scope or qualifiers.
  Any needed formatting, counting, sorting, comparison, or summarization can
  be done in final_answer and does not require further GUI interaction.
- For a navigation task:
  return complete only when the requested destination is visibly reached and confirmed by trajectory actions.
- For an action, creation, or modification task:
  return complete only when the resulting visible GUI and trajectory actions confirm the intended outcome is actually achieved,
  and no further GUI interaction is required to fulfill the request outcomes such as confirmation, saving, or submission.
- Use the possible planned subtasks as supporting context for identifying task progress and
  potentially required remaining steps.
- Do not declare completion while a necessary planned requirement remains
  unfulfilled, unless the current GUI provides clear evidence that the
  requirement is unnecessary or already satisfied.
- When evidence is incomplete, ambiguous, merely related, or unsupported,
  return is_complete=false.
- When is_complete=false, final_answer must be null.
- When is_complete=true, final_answer must be a non-empty answer that directly
  answers the original task. For a pure action task, use a brief grounded
  confirmation.
- The reason must briefly identify the decisive visible evidence or the exact
  evidence/outcome still missing.

Return JSON only using this exact schema:
{
  "is_complete": false,
  "completion_confidence": 0.0,
  "reason": "short evidence-based reason",
  "final_answer": null
}

Additional rules:
- completion_confidence must be between 0 and 1.
- Use JSON booleans true and false, not strings.
- No markdown.
- No explanation outside JSON.
""".strip()
