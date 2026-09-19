from __future__ import annotations
import difflib
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any

from hgbp_agent.env.webarena_adapter import (
    StepResult,
    WebArenaAdapter,
)
from hgbp_agent.modules.actions.action_binder import (
    bind_action_to_browser,
)
from hgbp_agent.modules.actions.action_generator_context import (
    ActionHistoryRecord,
)
from hgbp_agent.modules.actions.gui_action import (
    ActionTypes,
    GUIAction,
)
from hgbp_agent.modules.controller.dfs_controller import (
    DFSDecision,
    DFSDecisionType,
)
from hgbp_agent.modules.actions.semantic_action_rebinder import (
    rebind_action,
)
from hgbp_agent.modules.execution.execution_errors import (
    ReplayError,
)
from hgbp_agent.modules.actions.actions_errors import (
    ActionRebindingError,
)
from hgbp_agent.modules.memory.episode_trace import EpisodeTrace
from hgbp_agent.modules.state.gui_state import GUIState
from hgbp_agent.modules.state.state_observer import StateObserver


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
    state_difference_tolerance: float = 0.05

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
            self.episode_trace.add_initial_state(
                observation=observation,
                info=self.adapter.last_info,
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
        start_time = time.perf_counter()
        agent_action = decision.action
        
        action_record = ActionHistoryRecord.capture(
            action=agent_action,
            state=decision.state,
        )

        start = time.perf_counter()
        step_result = self._execute_agent_action(
            action=agent_action,
            state=decision.state,
        )

        print(
            "Executor: browser/env time:",
            time.perf_counter() - start,
        )
        
        # Store the stable agent action, not the temporary browser action.
        path_actions = (
            decision.state.path_actions
            + (agent_action,)
        )

        path_source_states = (
            decision.state.path_source_states
            + (decision.state,)
        )

        start = time.perf_counter()
        new_state = self.state_observer.to_state(
            observation=step_result.observation,
            info=step_result.info,
            path_actions=path_actions,
            path_source_states=path_source_states,
        )
        print(
            "Executor: state observer time:",
            time.perf_counter() - start,
        )
        self._record_episode_step(
            action=agent_action,
            step_result=step_result,
        )
        time_taken = time.perf_counter() - start_time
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

        start_time = time.perf_counter()

        target_state = decision.target_state

        print(
            "Executor: Executing BACKTRACK to target state id:",
            target_state.state_id,
        )

        # Every stored action must have its original source state.
        if (
            len(target_state.path_actions)
            != len(target_state.path_source_states)
        ):
            raise ReplayError(
                (
                    "Invalid replay path: path_actions and "
                    "path_source_states have different lengths. "
                    f"actions={len(target_state.path_actions)}, "
                    f"source_states="
                    f"{len(target_state.path_source_states)}"
                ),
                state=decision.state,
                reset_performed=False,
                replayed_action_count=0,
            )

        # Reset WebArena to its clean initial logged-in state.
        initial_observation = self.adapter.reset(
            self.task_config_path
        )

        if (
            self.episode_trace is not None
            and self.reset_trace_on_backtrack
        ):
            self.episode_trace.reset()
            self.episode_trace.add_initial_state(
                observation=initial_observation,
                info=self.adapter.last_info
            )

        current_state = self.state_observer.to_state(
            observation=initial_observation,
            info=self.adapter.last_info,
            path_actions=(),
            path_source_states=(),
        )

        replay_actions: list[GUIAction] = []
        replay_action_records: list[
            ActionHistoryRecord
        ] = []
        step_results: list[StepResult] = []

        for replay_index, (
            stored_action,
            original_source_state,
        ) in enumerate(
            zip(
                target_state.path_actions,
                target_state.path_source_states,
            ),
            start=1,
        ):
            # Before executing this action, replay must have
            # reconstructed the same logical source state.
            if (
                current_state.state_id
                != original_source_state.state_id
            ):
                raise ReplayError(
                    (
                        "Replay source-state mismatch at step "
                        f"{replay_index}: expected "
                        f"{original_source_state.state_id}, "
                        f"got {current_state.state_id}. "
                        f"Action: {stored_action.to_raw()}"
                    ),
                    state=current_state,
                    reset_performed=True,
                    replayed_action_count=len(replay_actions),
                )

            # Translate the old action element ID into the ID of
            # the same semantic element in the current observation.
            try:
                rebound_action = rebind_action(
                    action=stored_action,
                    old_state=original_source_state,
                    new_state=current_state,
                )
            except ActionRebindingError as exc:
                raise ReplayError(
                    (
                        "Replay action rebinding failed at step "
                        f"{replay_index}: "
                        f"{stored_action.to_raw()}"
                    ),
                    state=current_state,
                    reset_performed=True,
                    replayed_action_count=len(replay_actions),
                ) from exc

            print(
                "Executor: Replay action:",
                stored_action.to_raw(),
                "->",
                rebound_action.to_raw(),
            )

            # Capture semantic information from the state in which
            # this action was originally executed.
            action_record = ActionHistoryRecord.capture(
                action=stored_action,
                state=original_source_state,
            )

            # Execute the rebound action against the current layout.
            step_result = self._execute_agent_action(
                action=rebound_action,
                state=current_state,
            )

            # Keep the original stable path action in memory.
            replay_actions.append(stored_action)
            replay_action_records.append(action_record)
            step_results.append(step_result)
            
            self._record_episode_step(
                action=stored_action,
                step_result=step_result,
            )

            # Reconstruct the logical path metadata up to this step.
            current_state = self.state_observer.to_state(
                observation=step_result.observation,
                info=step_result.info,
                path_actions=(
                    target_state.path_actions[
                        :replay_index
                    ]
                ),
                path_source_states=(
                    target_state.path_source_states[
                        :replay_index
                    ]
                ),
            )

            # The successor of this action should equal the source
            # state of the next action. For the last action, it
            # should equal the requested backtracking target.
            if replay_index < len(
                target_state.path_source_states
            ):
                expected_state = (
                    target_state.path_source_states[
                        replay_index
                    ]
                )
            else:
                expected_state = target_state

            if current_state.state_id != expected_state.state_id:
                difference = self._state_difference_ratio(
                    expected_state,
                    current_state,
                )

                print(
                    "Executor: Replay state difference:",
                    f"{difference * 100:.2f}%",
                )

                same_url = (
                    current_state.url
                    == expected_state.url
                )
                
                diff = difflib.unified_diff(
                    expected_state.canonical_text.splitlines(),
                    current_state.canonical_text.splitlines(),
                    fromfile="expected",
                    tofile="replay",
                    lineterm="",
                )

                print("State mismatch during replay:")
                print("\n".join(diff))

                if same_url and difference <= self.state_difference_tolerance:
                    print(
                        "Executor: Accepting replay state "
                        "as approximately equivalent."
                    )

                    current_state.state_id = (
                        expected_state.state_id
                    )

                else:
                    raise ReplayError(
                        (
                            "Replay successor-state mismatch at step "
                            f"{replay_index}: action "
                            f"{stored_action.to_raw()!r} expected "
                            f"state {expected_state.state_id}, "
                            f"but produced "
                            f"{current_state.state_id}. "
                            f"Difference="
                            f"{difference * 100:.2f}%."
                        ),
                        state=current_state,
                        reset_performed=True,
                        replayed_action_count=len(replay_actions),
                    )

            if (
                self.stop_replay_if_env_done
                and step_result.done
            ):
                break

        # Final guarantee: replay must end at the requested state.
        if current_state.state_id != target_state.state_id:
            raise ReplayError(
                (
                    "Replay ended at the wrong state: "
                    f"expected {target_state.state_id}, "
                    f"got {current_state.state_id}."
                ),
                state=current_state,
                reset_performed=True,
                replayed_action_count=len(replay_actions),
            )

        time_taken = (
            time.perf_counter()
            - start_time
        )

        print(
            "Executor: Backtrack Replay execution time: "
            f"{time_taken:.2f} seconds"
        )

        return ExecutionResult(
            mode=ExecutionMode.BACKTRACK_REPLAY,
            decision=decision,
            state=current_state,
            executed_actions=tuple(replay_actions),
            executed_action_records=tuple(
                replay_action_records
            ),
            step_results=tuple(step_results),
            observation=current_state.raw_observation,
            info=current_state.metadata,
            reward=self.adapter.last_reward,
            terminated=self.adapter.terminated,
            truncated=self.adapter.truncated,
        )
        
    @staticmethod
    def _state_difference_ratio(
        expected_state: GUIState,
        replay_state: GUIState,
    ) -> float:
        expected_lines = (
            expected_state.canonical_text.splitlines()
        )
        replay_lines = (
            replay_state.canonical_text.splitlines()
        )

        matcher = difflib.SequenceMatcher(
            None,
            expected_lines,
            replay_lines,
            autojunk=False,
        )

        return 1.0 - matcher.ratio()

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

        browser_action = bind_action_to_browser(
            action=action,
            state=state,
        )

        if (
            action.action_type == ActionTypes.TYPE
            and element is not None
            and element.role.lower() in {
                "textbox",
                "searchbox",
            }
        ):
            if browser_action.element_id is None:
                raise RuntimeError(
                    "TYPE action has no browser element ID."
                )

            print(
                "Executor: Clearing existing text before TYPE:",
                element.name,
            )

            self.adapter.clear_text_field(
                browser_action.element_id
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
                target_name=element.name,
                trace_action=browser_action.to_raw(),
            )

        print(
            "Executor: Browser action:",
            browser_action.to_raw(),
        )
        
        if (
            action.action_type
            == ActionTypes.CLICK
        ):
            return self.adapter.execute_click(
                browser_action.to_raw()
            )

        return self.adapter.execute_action(
            browser_action.to_raw()
        )
            
    @staticmethod
    def _text_field_has_value(
        element,
        state: GUIState,
    ) -> bool:
        for child_id in element.children_ids:
            child = state.elements.get(child_id)

            if child is None:
                continue

            if (
                child.role.lower() == "statictext"
                and child.name.strip()
            ):
                return True

        return False