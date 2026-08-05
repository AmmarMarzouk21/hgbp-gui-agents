from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any

from online_dfs_agent.env.webarena_adapter import (
    StepResult,
    WebArenaAdapter,
)
from online_dfs_agent.modules.actions.action_binder import (
    bind_action_to_browser,
)
from online_dfs_agent.modules.actions.action_generator_context import (
    ActionHistoryRecord,
)
from online_dfs_agent.modules.actions.gui_action import (
    ActionTypes,
    GUIAction,
)
from online_dfs_agent.modules.controller.dfs_controller import (
    DFSDecision,
    DFSDecisionType,
)
from online_dfs_agent.modules.memory.episode_trace import EpisodeTrace
from online_dfs_agent.modules.state.gui_state import GUIState
from online_dfs_agent.modules.state.state_observer import StateObserver


class ExecutionMode(str, Enum):
    RESET = "reset"
    EXPLORE = "explore"
    BACKTRACK_REPLAY = "backtrack_replay"
    NO_OP = "no_op"


@dataclass(frozen=True)
class ExecutionResult:
    """
    Result returned by Executor after applying a DFSDecision.

    Important:
    - For EXPLORE, executed_actions contains exactly the explored action.
    - For BACKTRACK_REPLAY, executed_actions contains the replayed target path.
    - For DONE decisions, executed_actions is empty.
    """

    mode: ExecutionMode
    state: GUIState

    decision: DFSDecision | None = None

    executed_actions: tuple[GUIAction, ...] = ()
    executed_action_records: tuple[ActionHistoryRecord, ...] = ()
    step_results: tuple[StepResult, ...] = ()

    observation: Any | None = None
    info: dict[str, Any] = field(default_factory=dict)

    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass
class Executor:
    """
    Apply DFS decisions to the WebArena environment.

    Responsibilities:
    - reset the task environment
    - execute one EXPLORE action
    - reset and replay for BACKTRACK
    - return the resulting GUIState
    """

    adapter: WebArenaAdapter
    state_observer: StateObserver
    task_config_path: str

    episode_trace: EpisodeTrace | None = None

    reset_trace_on_backtrack: bool = True
    stop_replay_if_env_done: bool = True

    def reset_to_initial_state(self) -> ExecutionResult:
        """
        Reset the task and return the initial GUIState.
        Use this once at the beginning of a run.
        """
        observation = self.adapter.reset(
            self.task_config_path
        )

        if self.episode_trace is not None:
            self.episode_trace.reset()
            self.episode_trace.add_initial_observation(
                observation
            )

        state = self.state_observer.to_state(
            observation=observation,
            info=self.adapter.last_info,
            path_actions=(),
        )

        return ExecutionResult(
            mode=ExecutionMode.RESET,
            state=state,
            observation=observation,
            info=self.adapter.last_info,
            reward=self.adapter.last_reward,
            terminated=self.adapter.terminated,
            truncated=self.adapter.truncated,
        )

    def execute(
        self,
        decision: DFSDecision,
    ) -> ExecutionResult:
        """
        Apply a DFSDecision and return the resulting GUIState.
        """
        if decision.decision_type == DFSDecisionType.EXPLORE:
            return self._execute_explore(decision)

        if decision.decision_type == DFSDecisionType.BACKTRACK:
            return self._execute_backtrack(decision)

        return self._no_op(decision)

    def _execute_explore(
        self,
        decision: DFSDecision,
    ) -> ExecutionResult:
        if decision.action is None:
            raise ValueError(
                "EXPLORE decision must contain an action"
            )
        start_time = time.time()
        agent_action = decision.action
        
        action_record = ActionHistoryRecord.capture(
            action=agent_action,
            state=decision.state,
        )

        step_result = self._execute_agent_action(
            action=agent_action,
            state=decision.state,
        )

        # Store the stable agent action, not the temporary browser action.
        path_actions = (
            decision.state.path_actions
            + (agent_action,)
        )

        new_state = self.state_observer.to_state(
            observation=step_result.observation,
            info=step_result.info,
            path_actions=path_actions,
        )

        self._record_episode_step(
            action=agent_action,
            step_result=step_result,
        )
        time_taken = time.time() - start_time
        print(f"Executor: Explore Action execution time: {time_taken:.2f} seconds")
        return ExecutionResult(
            mode=ExecutionMode.EXPLORE,
            decision=decision,
            state=new_state,
            executed_actions=(agent_action,),
            executed_action_records=(action_record,),
            step_results=(step_result,),
            observation=new_state.raw_observation,
            info=new_state.metadata,
            reward=step_result.reward,
            terminated=step_result.terminated,
            truncated=step_result.truncated,
        )

    def _execute_backtrack(
        self,
        decision: DFSDecision,
    ) -> ExecutionResult:
        if decision.target_state is None:
            raise ValueError(
                "BACKTRACK decision must contain a target state"
            )

        start_time = time.time()
        print(
            "Executor: Executing BACKTRACK to target state id:",
            decision.target_state.state_id,
        )

        target_state = decision.target_state

        initial_observation = self.adapter.reset(
            self.task_config_path
        )

        if (
            self.episode_trace is not None
            and self.reset_trace_on_backtrack
        ):
            self.episode_trace.reset()
            self.episode_trace.add_initial_observation(
                initial_observation
            )

        current_state = self.state_observer.to_state(
            observation=initial_observation,
            info=self.adapter.last_info,
            path_actions=(),
        )

        replay_actions: list[GUIAction] = []
        replay_action_records: list[ActionHistoryRecord] = []
        step_results: list[StepResult] = []

        for agent_action in target_state.path_actions:
            action_record = ActionHistoryRecord.capture(
                action=agent_action,
                state=current_state,
            )
            step_result = self._execute_agent_action(
                action=agent_action,
                state=current_state,
            )

            replay_actions.append(agent_action)
            replay_action_records.append(action_record)
            step_results.append(step_result)

            current_state = self.state_observer.to_state(
                observation=step_result.observation,
                info=step_result.info,
                path_actions=tuple(replay_actions),
            )

            self._record_episode_step(
                action=agent_action,
                step_result=step_result,
            )

            if (
                self.stop_replay_if_env_done
                and step_result.done
            ):
                break

        time_taken = time.time() - start_time
        print(f"Executor: Backtrack Replay execution time: {time_taken:.2f} seconds")
        return ExecutionResult(
            mode=ExecutionMode.BACKTRACK_REPLAY,
            decision=decision,
            state=current_state,
            executed_actions=tuple(replay_actions),
            executed_action_records=tuple(replay_action_records),
            step_results=tuple(step_results),
            observation=current_state.raw_observation,
            info=current_state.metadata,
            reward=self.adapter.last_reward,
            terminated=self.adapter.terminated,
            truncated=self.adapter.truncated,
        )

    def _no_op(
        self,
        decision: DFSDecision,
    ) -> ExecutionResult:
        """
        DONE_SUCCESS and DONE_FAILURE do not execute environment actions.
        """
        return ExecutionResult(
            mode=ExecutionMode.NO_OP,
            decision=decision,
            state=decision.state,
            observation=self.adapter.observe(),
            info=self.adapter.last_info,
            reward=self.adapter.last_reward,
            terminated=self.adapter.terminated,
            truncated=self.adapter.truncated,
        )

    def _record_episode_step(
        self,
        action: GUIAction,
        step_result: StepResult,
    ) -> None:
        if self.episode_trace is None:
            return

        self.episode_trace.add_step(
            raw_action=action.to_raw(),
            env_action=step_result.env_action,
            observation=step_result.observation,
            reward=step_result.reward,
            terminated=step_result.terminated,
            truncated=step_result.truncated,
            info=step_result.info,
        )
        
    def _execute_agent_action(
        self,
        action: GUIAction,
        state: GUIState,
    ) -> StepResult:
        element = None

        if action.element_id is not None:
            element = state.elements.get(
                int(action.element_id)
            )

        if (
            action.action_type == ActionTypes.CLICK
            and element is not None
            and element.role.lower() == "generic"
        ):
            print(
                "Executor: Generic text click:",
                element.name,
            )

            return self.adapter.execute_generic_click(
                element.name
            )

        browser_action = bind_action_to_browser(
            action=action,
            state=state,
        )

        print(
            "Executor: Browser action:",
            browser_action.to_raw(),
        )

        return self.adapter.execute_action(
            browser_action.to_raw()
        )