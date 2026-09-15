from __future__ import annotations

from dataclasses import dataclass

from online_dfs_agent.modules.controller.dfs_controller import OnlineDFSController
from online_dfs_agent.modules.execution.executor import ExecutionMode, ExecutionResult


@dataclass
class RunMetrics:
    exploration_actions: int = 0
    replay_actions: int = 0

    backtrack_count: int = 0
    recovery_reset_count: int = 0
    replay_failures: int = 0

    agent_runtime_seconds: float = 0.0
    evaluation_runtime_seconds: float = 0.0

    @property
    def total_environment_actions(self) -> int:
        return (
            self.exploration_actions
            + self.replay_actions
        )
        
        
def record_execution_metrics(
    metrics: RunMetrics,
    execution_result: ExecutionResult,
) -> None:
    if execution_result.mode == ExecutionMode.EXPLORE:
        metrics.exploration_actions += len(
            execution_result.executed_actions
        )
        return

    if execution_result.mode == ExecutionMode.BACKTRACK_REPLAY:
        metrics.recovery_reset_count += 1
        metrics.replay_actions += len(
            execution_result.executed_actions
        )
        
        
def finalize_agent_metrics(
    *,
    metrics: RunMetrics,
    controller: OnlineDFSController,
    agent_start_time: float,
    agent_end_time: float,
) -> None:
    metrics.agent_runtime_seconds = (
        agent_end_time - agent_start_time
    )
    metrics.backtrack_count = (
        controller.backtrack_count
    )