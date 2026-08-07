from __future__ import annotations

from dataclasses import dataclass, field

from online_dfs_agent.modules.actions.gui_action import GUIAction


@dataclass(frozen=True)
class FailedPathRecord:
    """
    Records a path that caused DFS to backtrack.

    """

    source_state_id: str
    target_state_id: str | None

    # Complete active path at the time of failure.
    path_actions: tuple[GUIAction, ...]

    reason: str
    depth: int
    step_count: int
    backtrack_count: int

    # Only the suffix abandoned during this backtrack.
    failed_branch_actions: tuple[GUIAction, ...] = ()

    # Semantic descriptions captured when those actions were executed.
    failed_branch_descriptions: tuple[str, ...] = ()


@dataclass
class FailureMemory:
    """
    Stores failed/backtracked exploration branches.

    This is different from:
    - ExecutionMemory: current executed trajectory
    - StateMemory: discovered GUI states for replay
    - EpisodeTrace: WebArena validator trajectory
    """

    failed_paths: list[FailedPathRecord] = field(default_factory=list)

    def reset(self) -> None:
        self.failed_paths.clear()

    def add_failed_path(
        self,
        source_state_id: str,
        path_actions: tuple[GUIAction, ...],
        reason: str,
        target_state_id: str | None = None,
        step_count: int = 0,
        backtrack_count: int = 0,
        failed_branch_actions: tuple[GUIAction, ...] = (),
        failed_branch_descriptions: tuple[str, ...] = (),
    ) -> None:
        self.failed_paths.append(
            FailedPathRecord(
                source_state_id=source_state_id,
                target_state_id=target_state_id,
                path_actions=path_actions,
                reason=reason,
                depth=len(path_actions),
                step_count=step_count,
                backtrack_count=backtrack_count,
                failed_branch_actions=failed_branch_actions,
                failed_branch_descriptions=failed_branch_descriptions,
            )
        )

    def num_failed_paths(self) -> int:
        return len(self.failed_paths)

    def last_failed_path(self) -> FailedPathRecord | None:
        if not self.failed_paths:
            return None

        return self.failed_paths[-1]

    def failed_action_sequences(self) -> list[tuple[GUIAction, ...]]:
        return [record.path_actions for record in self.failed_paths]