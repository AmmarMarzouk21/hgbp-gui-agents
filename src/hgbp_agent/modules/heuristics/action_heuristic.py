from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol

from hgbp_agent.llm.llm_client import (
    LLMClientProtocol,
    OllamaNativeLLMClient,
)
from hgbp_agent.modules.actions.action_generator_context import (
    ActionGenerationContext,
    ActionHistoryRecord,
)
from hgbp_agent.modules.actions.gui_action import GUIAction
from hgbp_agent.modules.memory.failure_memory import (
    FailedPathRecord,
)
from hgbp_agent.modules.state.gui_state import GUIState
from hgbp_agent.utils.helper_functions import (
    format_current_url,
)


@dataclass(frozen=True)
class ScoredAction:
    action: GUIAction
    score: float
    sample_scores: tuple[float, ...]
    reasons: tuple[str, ...]


class ActionHeuristicProtocol(Protocol):
    def score_actions(
        self,
        *,
        state: GUIState,
        actions: tuple[GUIAction, ...],
        context: ActionGenerationContext,
    ) -> list[ScoredAction]: ...


@dataclass
class NoOpActionHeuristic:
    """
    Preserve the supplied action order.

    Useful for tests and for running the controller without
    heuristic guidance.
    """

    def score_actions(
        self,
        *,
        state: GUIState,
        actions: tuple[GUIAction, ...],
        context: ActionGenerationContext,
    ) -> list[ScoredAction]:
        return [
            ScoredAction(
                action=action,
                score=0.5,
                sample_scores=(0.5,),
                reasons=("No heuristic guidance.",),
            )
            for action in actions
        ]


@dataclass
class LLMActionHeuristic:
    """
    Score filtered candidate actions by their utility as the next
    DFS branch to explore.
    """

    llm_client: LLMClientProtocol = field(default_factory=OllamaNativeLLMClient)

    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 6000
    reasoning_effort: str = "medium"

    num_samples: int = 1

    max_current_observation_chars: int = 35000
    max_history_observation_chars: int = 15000
    max_history_actions: int = 20
    max_history_observations: int = 2
    max_failed_paths: int = 10

    scoring_calls: int = field(
        default=0,
        init=False,
    )

    llm_calls: int = field(
        default=0,
        init=False,
    )

    actions_scored: int = field(
        default=0,
        init=False,
    )

    def score_actions(
        self,
        *,
        state: GUIState,
        actions: tuple[GUIAction, ...],
        context: ActionGenerationContext,
    ) -> list[ScoredAction]:
        if not actions:
            return []

        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")

        self.scoring_calls += 1
        self.actions_scored += len(actions)

        candidate_ids = {
            self._candidate_id(index): action
            for index, action in enumerate(
                actions,
                start=1,
            )
        }

        scores_by_id: dict[str, list[float]] = {
            candidate_id: [] for candidate_id in candidate_ids
        }

        reasons_by_id: dict[str, list[str]] = {
            candidate_id: [] for candidate_id in candidate_ids
        }

        for sample_index in range(self.num_samples):
            print(
                "LLMActionHeuristic: scoring sample",
                sample_index + 1,
                "of",
                self.num_samples,
            )

            response = self.llm_client.chat(
                system_prompt=self._system_prompt(),
                user_prompt=self._user_prompt(
                    state=state,
                    actions=actions,
                    context=context,
                ),
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                module="heuristic_scorer",
                phase="agent",
            )

            self.llm_calls += 1

            print(
                "LLMActionHeuristic response:",
                response,
            )

            try:
                parsed_scores = self._parse_response(
                    response=response,
                    valid_candidate_ids=set(candidate_ids),
                )
            except Exception as exc:
                print(
                    "LLMActionHeuristic: " "could not parse sample:",
                    exc,
                )
                continue

            for (
                candidate_id,
                score,
                reason,
            ) in parsed_scores:
                scores_by_id[candidate_id].append(score)

                if reason:
                    reasons_by_id[candidate_id].append(reason)

        scored_actions: list[ScoredAction] = []

        for candidate_id, action in candidate_ids.items():
            sample_scores = tuple(scores_by_id[candidate_id])

            if sample_scores:
                final_score = sum(sample_scores) / len(sample_scores)
            else:
                # The action already passed filtering.
                # Missing heuristic evidence should therefore
                # remain neutral rather than being treated as bad.
                final_score = 0.5

            reasons = tuple(reasons_by_id[candidate_id])

            scored_actions.append(
                ScoredAction(
                    action=action,
                    score=final_score,
                    sample_scores=sample_scores,
                    reasons=reasons,
                )
            )

        # Python performs the final ranking.
        # sorted() is stable, so equal scores retain
        # the original filtered action order.
        scored_actions.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        print("LLMActionHeuristic ranking:")

        for rank, item in enumerate(
            scored_actions,
            start=1,
        ):
            print(
                rank,
                f"score={item.score:.3f}",
                f"samples={item.sample_scores}",
                item.action.to_raw(),
            )

        return scored_actions

    def _system_prompt(self) -> str:
        return (
            "You are the heuristic scoring module of a GUI search agent. "
            "The candidate actions have already passed a separate plausibility "
            "filter. Your job is not to remove actions, but to score every "
            "candidate according to how useful it is as the next branch for "
            "the search agent to explore. "
            "Use the original user task as the primary objective. "
            "The plan is advisory only and may be incomplete or wrong. "
            "The heuristic score represents estimated action utility for "
            "making progress toward eventual task completion. It is NOT a "
            "literal calibrated probability that the entire task will succeed. "
            "Use only available evidence from the current GUI, trajectory, "
            "previous observations, plan, and exhausted branches. "
            "Do not predict an unseen action outcome as though it were fact. "
            "An uncertain action may still deserve a reasonable score when "
            "it is a useful information-gathering or exploratory action. "
            "Lower a score because of failed-path history only when the "
            "candidate meaningfully repeats an approach that was actually "
            "demonstrated to be ineffective. "
            "Score every supplied candidate independently on a scale from "
            "0.0 to 1.0, while also comparing their relative usefulness. "
            "Return JSON only."
        )

    def _user_prompt(
        self,
        *,
        state: GUIState,
        actions: tuple[GUIAction, ...],
        context: ActionGenerationContext,
    ) -> str:
        return f"""
Original task:
{context.task_instruction}

Initial advisory plan:
{context.plan_text()}

Current URL:
{format_current_url(state.url)}

Current page title:
{state.title}

Current trajectory actions:
{context.recent_action_text(
    max_actions=self.max_history_actions,
)}

Previously exhausted branches:
{self._format_failed_paths(
    context.failed_paths,
)}

Previous observations:
{context.recent_observation_text(
    max_observations=self.max_history_observations,
    max_chars_per_observation=self.max_history_observation_chars,
)}

Current observation:
{self._truncate(
    state.observation_text,
    self.max_current_observation_chars,
)}

Filtered candidate actions:
{self._format_actions(
    actions=actions,
    state=state,
)}

Score interpretation:

0.00 - 0.20:
Little or no evidence that the action helps the unresolved task,
or it meaningfully repeats a demonstrated failed direction.

0.20 - 0.40:
Weakly relevant. It has a possible connection, but little evidence
that it is a useful next branch.

0.40 - 0.60:
Plausible but uncertain.

0.60 - 0.80:
Strongly connected to an unresolved requirement of the task.

0.80 - 1.00:
Directly supported by the current GUI and strongly advances an
important unresolved requirement of the task.

Return JSON only using this schema:

{{
  "scores": [
    {{
      "candidate_id": "H0001",
      "score": 0.75,
      "reason": "short evidence-based reason"
    }}
  ]
}}

Rules:
- Return exactly one score for every filtered candidate.
- Use only candidate IDs shown above.
- Scores must be numbers between 0.0 and 1.0.
- Do not omit uncertain candidates; score them.
- Do not invent the result of an action before it has been executed.
- Do not treat the initial plan as stronger evidence than the task or GUI.
- Do not assume a failed attempt proves which alternative will work.
- Keep each reason short.
- Do not return markdown.
""".strip()

    def _format_actions(
        self,
        *,
        actions: tuple[GUIAction, ...],
        state: GUIState,
    ) -> str:
        lines: list[str] = []

        for index, action in enumerate(
            actions,
            start=1,
        ):
            candidate_id = self._candidate_id(index)

            semantic_record = ActionHistoryRecord.capture(
                action=action,
                state=state,
            )

            lines.append(f"{candidate_id} | " f"{semantic_record.as_text()}")

        return "\n".join(lines)

    def _format_failed_paths(
        self,
        failed_paths: tuple[
            FailedPathRecord,
            ...,
        ],
    ) -> str:
        if not failed_paths:
            return "No exhausted branches " "recorded yet."

        recent = failed_paths[-self.max_failed_paths :]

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
                actions = "  - No semantic branch " "actions recorded."

            chunks.append(f"{index}. Exhausted branch:\n" f"{actions}")

        return "\n".join(chunks)

    def _parse_response(
        self,
        *,
        response: str,
        valid_candidate_ids: set[str],
    ) -> list[tuple[str, float, str]]:
        data = self._parse_json(response)

        raw_scores = data.get(
            "scores",
            [],
        )

        if not isinstance(
            raw_scores,
            list,
        ):
            raise TypeError("'scores' must be a list.")

        parsed: list[tuple[str, float, str]] = []

        seen_ids: set[str] = set()

        for item in raw_scores:
            if not isinstance(
                item,
                dict,
            ):
                continue

            raw_candidate_id = item.get("candidate_id")

            raw_score = item.get("score")

            raw_reason = item.get(
                "reason",
                "",
            )

            if not isinstance(
                raw_candidate_id,
                str,
            ):
                continue

            candidate_id = raw_candidate_id.strip().upper()

            if candidate_id not in valid_candidate_ids:
                continue

            if candidate_id in seen_ids:
                continue

            if isinstance(raw_score, bool) or not isinstance(
                raw_score,
                (int, float),
            ):
                continue

            score = float(raw_score)

            if not 0.0 <= score <= 1.0:
                continue

            reason = (
                raw_reason.strip()
                if isinstance(
                    raw_reason,
                    str,
                )
                else ""
            )

            parsed.append(
                (
                    candidate_id,
                    score,
                    reason,
                )
            )

            seen_ids.add(candidate_id)

        return parsed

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
                raise ValueError("Could not parse heuristic " "JSON response.")

            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise TypeError("Heuristic response must " "be a JSON object.")

        return parsed

    @staticmethod
    def _candidate_id(
        index: int,
    ) -> str:
        return f"H{index:04d}"

    @staticmethod
    def _truncate(
        text: str,
        max_chars: int,
    ) -> str:
        if len(text) <= max_chars:
            return text

        head_size = max_chars * 2 // 3

        tail_size = max_chars - head_size

        return text[:head_size] + "\n\n...[middle omitted]...\n\n" + text[-tail_size:]
