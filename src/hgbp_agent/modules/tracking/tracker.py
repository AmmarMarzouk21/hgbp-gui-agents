from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

from hgbp_agent.llm.llm_client import (
    LLMClientProtocol,
    OllamaNativeLLMClient,
)
from hgbp_agent.modules.planning.task_plan import TaskPlan
from hgbp_agent.modules.state.gui_state import GUIState
from hgbp_agent.utils.helper_functions import format_current_url

if TYPE_CHECKING:
    from hgbp_agent.modules.actions.action_generator_context import (
        ActionHistoryRecord,
    )
    from hgbp_agent.modules.memory.failure_memory import (
        FailedPathRecord,
    )


class TrajectoryStatus(str, Enum):
    PROGRESSING = "progressing"
    STALLED = "stalled"
    RECOVERING = "recovering"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class TrackerResult:
    progress_summary: str
    current_situation: str
    next_objective: str
    guidance_notes: tuple[str, ...]
    trajectory_status: TrajectoryStatus

    def as_text(self) -> str:
        notes = (
            "\n".join(f"- {note}" for note in self.guidance_notes)
            if self.guidance_notes
            else "None."
        )

        return (
            f"Progress: {self.progress_summary}\n"
            f"Current situation: {self.current_situation}\n"
            f"Next objective: {self.next_objective}\n"
            f"Trajectory status: {self.trajectory_status.value}\n"
            f"Guidance notes:\n{notes}"
        )


@dataclass(frozen=True)
class TrackerContext:
    task_instruction: str
    current_state: GUIState

    previous_result: TrackerResult | None = None

    action_history: tuple[ActionHistoryRecord, ...] = ()
    failed_paths: tuple[FailedPathRecord, ...] = ()

    previous_observation: str | None = None

    plan: TaskPlan | None = None

    last_event: str = "initial"


class TrackerProtocol(Protocol):
    def track(
        self,
        context: TrackerContext,
    ) -> TrackerResult: ...


@dataclass
class LLMTracker:
    llm_client: LLMClientProtocol = field(default_factory=OllamaNativeLLMClient)

    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 3000
    reasoning_effort: str = "low"

    max_current_observation_chars: int = 25000
    max_previous_observation_chars: int = 8000
    max_history_actions: int = 10
    max_failed_paths: int = 3
    max_guidance_notes: int = 3

    def track(
        self,
        context: TrackerContext,
    ) -> TrackerResult:
        response = self.llm_client.chat(
            system_prompt=self._system_prompt(),
            user_prompt=self._user_prompt(context),
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            module="tracker",
            phase="agent",
        )

        print(
            "Tracker response:",
            response,
        )

        try:
            return self._parse_response(response)

        except ValueError as exc:
            print(
                "Could not parse tracker response:",
                exc,
            )

            return self._fallback_result(context)

    def _system_prompt(self) -> str:
        return (
            "You are the trajectory tracker of a GUI agent. "
            "You observe task execution from a high level and maintain a "
            "compact persistent understanding of what has happened. "
            "The original task is the primary objective. "
            "The initial plan is only a possible strategy and may be "
            "wrong, incomplete, vague, or outdated. Do not track plan-step "
            "completion and do not assume the plan must be followed. "
            "Use the current GUI observation as the primary evidence for "
            "what is currently true. "
            "Use the previous tracker result as memory, not as ground truth. "
            "Update, correct, compress, or remove old information when new "
            "evidence contradicts it. "
            "Preserve useful lessons learned earlier even after backtracking, "
            "but never claim that changes from an abandoned branch are still "
            "present in the current GUI. "
            "Notice repeated or ineffective behavior when supported by the "
            "trajectory, such as repeated actions with no useful effect, "
            "repeated invalid inputs, repeated unsuccessful search strategies, "
            "oscillation, or returning to known dead ends. "
            "Give concise guidance that can help another module avoid repeating "
            "such mistakes. "
            "Do not choose a concrete GUI action, element ID, click, type, or "
            "browser command. "
            "Do not decide whether the overall task is complete. "
            "Do not decide to backtrack or replan. "
            "Return JSON only."
        )

    def _user_prompt(
        self,
        context: TrackerContext,
    ) -> str:
        current_observation = self._truncate(
            context.current_state.observation_text,
            self.max_current_observation_chars,
        )

        previous_observation = (
            self._truncate(
                context.previous_observation,
                self.max_previous_observation_chars,
            )
            if context.previous_observation
            else "No distinct previous observation available."
        )

        return textwrap.dedent(f"""
            Original task:
            {context.task_instruction}

            Initial plan, advisory only:
            {self._format_plan(context.plan)}

            Previous tracker memory:
            {self._format_previous_result(context.previous_result)}

            Last execution event:
            {context.last_event}

            Current URL:
            {format_current_url(context.current_state.url)}

            Current page title:
            {context.current_state.title}

            Recent actions on the current logical trajectory:
            {self._format_actions(context.action_history)}

            Recently failed or abandoned branches:
            {self._format_failed_paths(context.failed_paths)}

            Previous distinct observation:
            {previous_observation}

            Current observation:
            {current_observation}

            Update the compact trajectory memory.

            Fields:
            - progress_summary:
              Briefly summarize useful progress or knowledge gained so far.
              Do not claim that abandoned GUI changes are still currently active.

            - current_situation:
              Describe what is important about the current GUI state right now.

            - next_objective:
              State the next high-level objective that would move the original
              task forward. Describe an outcome, not a concrete GUI action.

            - guidance_notes:
              At most {self.max_guidance_notes} short useful lessons or warnings.
              Include only information likely to help future action selection.
              Prefer evidence-backed lessons such as an input format that worked,
              an approach that repeatedly failed, or behavior that should not be
              repeated. Remove stale or irrelevant notes.

            - trajectory_status:
              "progressing" when useful progress is being made.
              "stalled" when recent behavior is repetitive or ineffective.
              "recovering" when the agent has just returned from a failed branch
              or is re-establishing useful progress after backtracking.
              "uncertain" when the evidence is insufficient.

            Return JSON only using this exact schema:
            {{
              "progress_summary": "short summary",
              "current_situation": "short description",
              "next_objective": "short high-level objective",
              "guidance_notes": [
                "short useful note"
              ],
              "trajectory_status": "progressing"
            }}
            """).strip()

    def _format_previous_result(
        self,
        result: TrackerResult | None,
    ) -> str:
        if result is None:
            return "No previous tracker memory."

        return result.as_text()

    def _format_plan(
        self,
        plan: TaskPlan | None,
    ) -> str:
        if plan is None or plan.is_empty():
            return "No plan available."

        return plan.as_text()

    def _format_actions(
        self,
        action_history: tuple[ActionHistoryRecord, ...],
    ) -> str:
        recent = action_history[-self.max_history_actions :]

        if not recent:
            return "No actions executed yet."

        return "\n".join(
            f"{index}. {record.as_text()}"
            for index, record in enumerate(
                recent,
                start=1,
            )
        )

    def _format_failed_paths(
        self,
        failed_paths: tuple[FailedPathRecord, ...],
    ) -> str:
        recent = failed_paths[-self.max_failed_paths :]

        if not recent:
            return "No failed branches recorded yet."

        chunks: list[str] = []

        for index, record in enumerate(
            recent,
            start=1,
        ):
            descriptions = record.failed_branch_descriptions

            if descriptions:
                actions = "\n".join(
                    f"  - {description}" for description in descriptions
                )
            else:
                actions = "  - No semantic actions recorded."

            chunks.append(f"{index}. Reason: {record.reason}\n" f"{actions}")

        return "\n".join(chunks)

    def _parse_response(
        self,
        response: str,
    ) -> TrackerResult:
        data = self._parse_json(response)

        progress_summary = self._required_string(
            data,
            "progress_summary",
            max_chars=600,
        )

        current_situation = self._required_string(
            data,
            "current_situation",
            max_chars=600,
        )

        next_objective = self._required_string(
            data,
            "next_objective",
            max_chars=400,
        )

        raw_status = data.get("trajectory_status")

        try:
            trajectory_status = TrajectoryStatus(str(raw_status).strip().lower())
        except ValueError:
            trajectory_status = TrajectoryStatus.UNCERTAIN

        raw_notes = data.get(
            "guidance_notes",
            [],
        )

        guidance_notes: list[str] = []

        if isinstance(raw_notes, list):
            for note in raw_notes:
                if not isinstance(note, str):
                    continue

                cleaned = self._clean_text(
                    note,
                    max_chars=300,
                )

                if not cleaned:
                    continue

                guidance_notes.append(cleaned)

                if len(guidance_notes) >= self.max_guidance_notes:
                    break

        return TrackerResult(
            progress_summary=progress_summary,
            current_situation=current_situation,
            next_objective=next_objective,
            guidance_notes=tuple(guidance_notes),
            trajectory_status=trajectory_status,
        )

    def _fallback_result(
        self,
        context: TrackerContext,
    ) -> TrackerResult:
        previous = context.previous_result

        return TrackerResult(
            progress_summary=(
                previous.progress_summary
                if previous is not None
                else "No reliable progress summary available yet."
            ),
            current_situation=(
                "Tracker could not reliably update its interpretation "
                "of the current GUI state."
            ),
            next_objective=(
                previous.next_objective
                if previous is not None
                else "Continue toward the original task using the current GUI evidence."
            ),
            guidance_notes=(previous.guidance_notes if previous is not None else ()),
            trajectory_status=(TrajectoryStatus.UNCERTAIN),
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
                raise ValueError("Could not parse tracker JSON " f"response: {text}")

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise TypeError("Tracker response must be " f"a JSON object: {text}")

        return parsed

    def _required_string(
        self,
        data: dict,
        field_name: str,
        *,
        max_chars: int,
    ) -> str:
        value = data.get(field_name)

        if not isinstance(value, str):
            raise TypeError(f"Tracker field {field_name!r} " "must be a string.")

        cleaned = self._clean_text(
            value,
            max_chars=max_chars,
        )

        if not cleaned:
            raise ValueError(f"Tracker field {field_name!r} " "must not be empty.")

        return cleaned

    @staticmethod
    def _clean_text(
        value: str,
        *,
        max_chars: int,
    ) -> str:
        value = re.sub(
            r"\s+",
            " ",
            value,
        ).strip()

        return value[:max_chars].rstrip()

    @staticmethod
    def _truncate(
        text: str,
        max_chars: int,
    ) -> str:
        text = text.strip()

        if len(text) <= max_chars:
            return text

        head_size = max_chars * 2 // 3
        tail_size = max_chars - head_size

        return text[:head_size] + "\n\n...[middle omitted]...\n\n" + text[-tail_size:]
