from __future__ import annotations

from dataclasses import dataclass

from hgbp_agent.modules.controller.dfs_controller import (
    DFSDecision,
    DFSDecisionType,
    OnlineDFSController,
)
from hgbp_agent.modules.execution.executor import ExecutionMode, ExecutionResult
from hgbp_agent.modules.state.gui_state import GUIState


@dataclass
class RunMetrics:
    exploration_actions: int = 0
    replay_actions: int = 0

    backtrack_count: int = 0
    backtrack_depth_total: int = 0
    max_backtrack_depth: int = 0

    recovery_reset_count: int = 0
    successful_recoveries: int = 0
    replay_failures: int = 0

    unique_states_visited: int = 0
    max_search_depth: int = 0
    final_path_length: int = 0

    agent_runtime_seconds: float = 0.0
    recovery_runtime_seconds: float = 0.0
    evaluation_runtime_seconds: float = 0.0

    action_generation_calls: int = 0
    candidate_actions_generated: int = 0
    candidate_actions_considered: int = 0
    selected_actions: int = 0
    
    heuristic_scoring_calls: int = 0
    heuristic_llm_calls: int = 0
    heuristic_actions_scored: int = 0

    frontier_reviews: int = 0
    frontier_new_actions: int = 0
    frontier_reordered: int = 0

    @property
    def total_environment_actions(self) -> int:
        return self.exploration_actions + self.replay_actions

    @property
    def average_backtrack_depth(self) -> float:
        if self.backtrack_count == 0:
            return 0.0

        return self.backtrack_depth_total / self.backtrack_count

    @property
    def recovery_success_rate(self) -> float | None:
        attempts = self.successful_recoveries + self.replay_failures

        if attempts == 0:
            return None

        return self.successful_recoveries / attempts


def record_execution_metrics(
    metrics: RunMetrics,
    execution_result: ExecutionResult,
) -> None:
    if execution_result.mode == ExecutionMode.EXPLORE:
        metrics.exploration_actions += len(execution_result.executed_actions)
        return

    if execution_result.mode == ExecutionMode.BACKTRACK_REPLAY:
        metrics.recovery_reset_count += 1
        metrics.successful_recoveries += 1
        metrics.replay_actions += len(execution_result.executed_actions)


def record_backtrack_decision(
    *,
    metrics: RunMetrics,
    decision: DFSDecision,
) -> None:
    if (
        decision.decision_type != DFSDecisionType.BACKTRACK
        or decision.target_state is None
    ):
        return

    depth = max(
        0,
        decision.state.depth - decision.target_state.depth,
    )

    metrics.backtrack_depth_total += depth
    metrics.max_backtrack_depth = max(
        metrics.max_backtrack_depth,
        depth,
    )


def finalize_agent_metrics(
    *,
    metrics: RunMetrics,
    controller: OnlineDFSController,
    final_state: GUIState,
    agent_start_time: float,
    agent_end_time: float,
) -> None:
    metrics.agent_runtime_seconds = agent_end_time - agent_start_time

    metrics.backtrack_count = controller.backtrack_count
    metrics.frontier_reviews = controller.frontier_reviews
    metrics.frontier_new_actions = controller.frontier_new_actions
    metrics.frontier_reordered = controller.frontier_reordered

    known_states = controller.state_memory.all_states()

    known_state_ids = {state.state_id for state in known_states}
    known_state_ids.add(final_state.state_id)

    metrics.unique_states_visited = len(known_state_ids)

    metrics.max_search_depth = max(
        [state.depth for state in known_states] + [final_state.depth]
    )

    metrics.final_path_length = final_state.depth

    action_generator = controller.action_generator

    metrics.action_generation_calls = getattr(
        action_generator,
        "generation_calls",
        0,
    )

    metrics.candidate_actions_generated = getattr(
        action_generator,
        "candidate_actions_generated",
        0,
    )

    metrics.candidate_actions_considered = getattr(
        action_generator,
        "candidate_actions_considered",
        0,
    )

    metrics.selected_actions = getattr(
        action_generator,
        "selected_actions",
        0,
    )


    heuristic_scorer = (
    controller.heuristic_scorer
    )

    metrics.heuristic_scoring_calls = getattr(
        heuristic_scorer,
        "scoring_calls",
        0,
    )

    metrics.heuristic_llm_calls = getattr(
        heuristic_scorer,
        "llm_calls",
        0,
    )

    metrics.heuristic_actions_scored = getattr(
        heuristic_scorer,
        "actions_scored",
        0,
    )