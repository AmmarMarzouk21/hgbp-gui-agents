from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class TrackerTransition:
    previous_state: GUIState
    action: ActionHistoryRecord
    resulting_state: GUIState


@dataclass(frozen=True)
class TrackerResult:
    overall_assessment: str
    recent_assessment: str
    current_situation: str
    next_objective: str
    lessons: tuple[str, ...]
    plan_needs_revision: bool = False
    plan_revision_reason: str = ""

    def as_text(self) -> str:
        lessons = (
            "\n".join(f"- {lesson}" for lesson in self.lessons)
            if self.lessons
            else "None."
        )

        return (
            f"Overall search assessment: {self.overall_assessment}\n"
            f"Recent trajectory assessment: {self.recent_assessment}\n"
            f"Current situation: {self.current_situation}\n"
            f"Next objective: {self.next_objective}\n"
            f"Plan revision requested: {self.plan_needs_revision}\n"
            f"Plan revision reason: {self.plan_revision_reason or 'None'}\n"
            f"Learned lessons:\n{lessons}"
        )


@dataclass(frozen=True)
class TrackerContext:
    task_instruction: str
    current_state: GUIState

    current_path_history: tuple[ActionHistoryRecord, ...] = ()
    recent_transitions: tuple[TrackerTransition, ...] = ()
    previous_result: TrackerResult | None = None

    failed_paths: tuple[FailedPathRecord, ...] = ()
    plan: TaskPlan | None = None

    update_reason: str = "periodic"


class TrackerProtocol(Protocol):
    update_interval_actions: int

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

    update_interval_actions: int = 5

    max_observation_chars_per_transition: int = 15000
    max_current_observation_chars: int = 25000
    max_failed_paths: int = 10
    max_lessons: int = 3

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

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            print(
                "Could not parse tracker response:",
                exc,
            )

            return self._fallback_result(context)

    def _system_prompt(self) -> str:
        return (
            "You are the trajectory tracker and critic of a GUI search agent. "
            "Your role is to maintain an evidence-based understanding of both "
            "the overall search and the most recent execution behavior. "

            "The original task is the primary objective. "
            "The initial plan is advisory only and may be incomplete, wrong, "
            "or outdated. Task alignment always takes priority over plan alignment. "

            "Analyze the search at two levels. "

            "FIRST, assess the overall search. "
            "Use the current logical DFS path, previously abandoned or failed "
            "branches, previous tracker memory, the current GUI, and the original "
            "task together. The abandoned branches are important parts of the "
            "search history even though they are no longer the current path. "
            "Use them to understand what has already been explored, what approaches "
            "were ineffective, and how the search as a whole has developed. "

            "For the overall assessment, determine whether the explored search "
            "is genuinely moving toward satisfying the original task. "
            "Notice important gaps such as overly narrow exploration, repeatedly "
            "pursuing the same unsuccessful idea, solving only part of the task, "
            "using a scope that does not match the task, or working on a page "
            "whose visible information cannot yet provide what the task requires. "

            "SECOND, assess the recent detailed transitions. "
            "Use the before-action-after transitions to determine what the latest "
            "actions actually changed, whether their intended effects were observed, "
            "and whether recent behavior is progressing toward the task, stalled, "
            "regressing, or drifting away from it. Also note whether the recent "
            "behavior follows the advisory plan, but do not assume following the "
            "plan means useful progress. "

            "Focus strictly on observed evidence. Determine what actually changed, "
            "what useful facts were learned, what previous beliefs were contradicted, "
            "what is currently true, and what remains unresolved. "

            "Compare the GUI state before and after each recent action. "
            "Distinguish between changing a UI control and actually applying, "
            "submitting, refreshing, or otherwise causing its downstream effect. "
            "A changed form field does not prove that displayed data was updated. "

            "When the effect or meaning of an action is ambiguous, explicitly "
            "treat it as unresolved rather than inventing a causal explanation. "

            "The previous tracker result is memory, not ground truth. "
            "Correct or discard previous beliefs when new evidence contradicts them. "

            "A failed attempt proves only that the attempted approach did not work "
            "as intended. It does NOT prove which alternative will work. "

            "Lessons must be durable and supported by observed action-result evidence. "
            "Do not invent input formats, workflows, website behavior, filter semantics, "
            "or strategies that have not been demonstrated. "

            "After backtracking, distinguish between the current recovered GUI state "
            "and knowledge learned from abandoned branches. Do not treat abandoned "
            "branch state as currently true. "

            "Do not choose concrete GUI actions. "
            "Do not mention element IDs. "
            "Do not tell the agent to click or type something. "
            "Do not decide whether the overall task is complete. "
            "Do not decide to backtrack. "
            "Assess whether the high-level plan itself needs revision, based "
            "on observed strategic failures, contradictions, or repeated lack "
            "of progress. Do not request revision merely because an action "
            "failed or backtracking occurred. Provide a concrete reason "
            "supported by the observations when revision is needed. "

            "The next objective must describe one desired high-level outcome, "
            "not a concrete GUI action sequence. "

            "Return JSON only."
        )

    def _user_prompt(
        self,
        context: TrackerContext,
    ) -> str:
        return textwrap.dedent(
            f"""
            Original task:
            {context.task_instruction}

            Initial plan, advisory only:
            {self._format_plan(context.plan)}

            Previous tracker memory:
            {self._format_previous_result(context.previous_result)}

            Tracker update reason:
            {context.update_reason}

            Current logical DFS path:
            {self._format_action_history(context.current_path_history)}

            Previously abandoned or failed DFS branches:
            These branches are important parts of the explored search history.
            Consider them together with the current logical path when assessing
            the search as a whole.
            {self._format_failed_paths(context.failed_paths)}

            Recent detailed before-action-after transitions:
            {self._format_transitions(context.recent_transitions)}

            Current GUI state:

            URL:
            {format_current_url(context.current_state.url)}

            Title:
            {context.current_state.title}

            Observation:
            {self._truncate(
                context.current_state.observation_text,
                self.max_current_observation_chars,
            )}

            Update the persistent trajectory memory.

            Return:
            {{
            "overall_assessment":
                "evidence-based assessment of the explored search as a whole, "
                "including whether it is aligned with the original task and any "
                "important global gap, narrow scope, repeated failed direction, "
                "or mismatch between the current approach and what the task requires",

            "recent_assessment":
                "assessment of the latest detailed transitions: what they actually "
                "changed and whether they made useful progress, stalled, regressed, "
                "or drifted away from the task and advisory plan",

            "current_situation":
                "what is important and currently true in the GUI",

            "next_objective":
                "one high-level outcome still needed to make progress toward "
                "the original task",

            "lessons": [
                "short durable evidence-backed lesson learned from observed behavior"
            ],
            "plan_needs_revision": false,
            "plan_revision_reason": "Evidence for revising the high-level approach, or empty when false"
            }}

            Rules:
            - Maximum {self.max_lessons} lessons.
            - The overall assessment must consider both the current logical path
            and the abandoned/failed branches.
            - Judge progress primarily against the original task.
            - The initial plan is only advisory.
            - Recent assessment must focus on the actual observed effects of the
            recent before-action-after transitions.
            - Point out when recent actions are locally successful but the overall
            approach is still insufficient for the task.
            - Point out task-scope mismatches supported by evidence, such as a
            narrow time range when the task requires a whole-history result.
            - Point out when the visible page or data does not yet contain the
            dimension or information required by the task.
            - Lessons describe only demonstrated facts or failed/successful attempts.
            - Do not turn ambiguity into a factual rule.
            - Do not guess which untried alternative will work.
            - Set plan_needs_revision to true only if evidence indicates the
              current high-level approach is ineffective, contradicted, or
              persistently unable to make progress toward the original task.
            - Do not request revision simply because of an isolated action
              failure, a routine tracker update, or normal DFS backtracking.
            - When plan_needs_revision is true, give an evidence-based reason.
            - Otherwise set it to false and leave plan_revision_reason empty.
            - next_objective must not specify clicks, element IDs, or exact
            action sequences.
            """
    ).strip()

    def _format_transitions(
        self,
        transitions: tuple[TrackerTransition, ...],
    ) -> str:
        if not transitions:
            return (
                "No new exploration transitions since " "the previous tracker update."
            )

        chunks: list[str] = []

        for index, transition in enumerate(
            transitions,
            start=1,
        ):
            previous_state = transition.previous_state
            resulting_state = transition.resulting_state

            chunks.append(
                f"Transition {index}:\n"
                f"Before action:\n"
                f"Title: {previous_state.title}\n"
                f"URL: {format_current_url(previous_state.url)}\n"
                f"Observation:\n"
                f"{self._truncate(previous_state.observation_text,self.max_observation_chars_per_transition,)}\n\n"
                f"Action:\n"
                f"{transition.action.as_text()}\n\n"
                f"After action:\n"
                f"Title: {resulting_state.title}\n"
                f"URL: {format_current_url(resulting_state.url)}\n"
                f"Observation:\n"
                f"{self._truncate(resulting_state.observation_text,self.max_observation_chars_per_transition,)}"
            )

        return "\n\n".join(chunks)

    def _format_action_history(
        self,
        actions: tuple[ActionHistoryRecord, ...],
    ) -> str:
        if not actions:
            return "No actions recorded yet."

        return "\n".join(
            f"{index}. {action.as_text()}"
            for index, action in enumerate(
                actions,
                start=1,
            )
        )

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

    def _format_failed_paths(
        self,
        failed_paths: tuple[FailedPathRecord, ...],
    ) -> str:
        recent = failed_paths[-self.max_failed_paths :]

        if not recent:
            return "No abandoned branches recorded."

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
                actions = "  - No semantic branch actions recorded."

            chunks.append(f"{index}. Reason: {record.reason}\n" f"{actions}")

        return "\n".join(chunks)

    def _parse_response(
        self,
        response: str,
    ) -> TrackerResult:
        data = self._parse_json(response)

        overall_assessment = self._required_string(
            data,
            "overall_assessment",
            max_chars=900,
        )

        recent_assessment = self._required_string(
            data,
            "recent_assessment",
            max_chars=900,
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

        raw_lessons = data.get(
            "lessons",
            [],
        )

        lessons: list[str] = []

        if isinstance(raw_lessons, list):
            for lesson in raw_lessons:
                if not isinstance(lesson, str):
                    continue

                cleaned = self._clean_text(
                    lesson,
                    max_chars=300,
                )

                if not cleaned:
                    continue

                lessons.append(cleaned)

                if len(lessons) >= self.max_lessons:
                    break

        raw_revision_flag = data.get("plan_needs_revision", False)
        raw_revision_reason = data.get("plan_revision_reason", "")
        revision_reason = (
            self._clean_text(raw_revision_reason, max_chars=300)
            if isinstance(raw_revision_reason, str)
            else ""
        )
        plan_needs_revision = raw_revision_flag is True and bool(revision_reason)

        return TrackerResult(
            overall_assessment=overall_assessment,
            recent_assessment=recent_assessment,
            current_situation=current_situation,
            next_objective=next_objective,
            lessons=tuple(lessons),
            plan_needs_revision=plan_needs_revision,
            plan_revision_reason=revision_reason if plan_needs_revision else "",
        )

    def _fallback_result(
        self,
        context: TrackerContext,
    ) -> TrackerResult:
        previous = context.previous_result

        return TrackerResult(
            overall_assessment=(
                previous.overall_assessment
                if previous is not None
                else "No reliable overall search assessment is available yet."
            ),
            recent_assessment=(
                "Tracker could not reliably assess the latest transitions."
            ),
            current_situation=(
                "Tracker could not reliably update its interpretation "
                "of the current GUI state."
            ),
            next_objective=(
                previous.next_objective
                if previous is not None
                else "Continue making progress toward the original task."
            ),
            lessons=(
                previous.lessons
                if previous is not None
                else ()
            ),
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
                raise ValueError(f"Could not parse tracker JSON response: {text}")

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise TypeError("Tracker response must be a JSON object.")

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

        return text[:max_chars] + "\n... (observation truncated)"
