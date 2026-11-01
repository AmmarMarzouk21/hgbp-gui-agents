from dataclasses import dataclass, field
from enum import Enum

from hgbp_agent.modules.actions.action_generator_context import ActionGenerationContext
from hgbp_agent.modules.actions.actions_errors import (
    ActionRebindingError,
)
from hgbp_agent.modules.actions.actions_generator import (
    ActionGeneratorProtocol,
    LLMActionGenerator,
)
from hgbp_agent.modules.actions.gui_action import GUIAction
from hgbp_agent.modules.actions.semantic_action_rebinder import (
    canonical_element_role,
    normalize_element_text,
    rebind_action,
)
from hgbp_agent.modules.completion.completion_detector import (
    CompletionResult,
)
from hgbp_agent.modules.heuristics.action_heuristic import (
    ActionHeuristicProtocol,
    NoOpActionHeuristic,
)
from hgbp_agent.modules.memory.failure_memory import FailureMemory
from hgbp_agent.modules.memory.state_memory import StateMemory
from hgbp_agent.modules.state.gui_state import (
    GUIState,
)


class DFSDecisionType(str, Enum):
    DONE_SUCCESS = "done_success"
    DONE_FAILURE = "done_failure"
    EXPLORE = "explore"
    BACKTRACK = "backtrack"


@dataclass(frozen=True)
class DFSDecision:
    """
    Output of the DFS controller.

    Four possible outputs:

    1. DONE_SUCCESS:
        Goal state reached.

    2. DONE_FAILURE:
        Search space exhausted. No actions left and no backtracking targets.

    3. EXPLORE:
        Execute `action`.

    4. BACKTRACK:
        Do not execute an action.
        Reset the environment and replay `target_state.path_actions`.
    """

    decision_type: DFSDecisionType
    state: GUIState
    reason: str

    action: GUIAction | None = None
    target_state: GUIState | None = None
    final_answer: str | None = None

    @property
    def is_done(self) -> bool:
        return self.decision_type in {
            DFSDecisionType.DONE_SUCCESS,
            DFSDecisionType.DONE_FAILURE,
        }

    @property
    def is_success(self) -> bool:
        return self.decision_type == DFSDecisionType.DONE_SUCCESS

    @property
    def is_failure(self) -> bool:
        return self.decision_type == DFSDecisionType.DONE_FAILURE

    @property
    def is_explore(self) -> bool:
        return self.decision_type == DFSDecisionType.EXPLORE

    @property
    def is_backtrack(self) -> bool:
        return self.decision_type == DFSDecisionType.BACKTRACK


@dataclass
class OnlineDFSController:
    """
    Online DFS controller adapted to the reset-and-replay GUI pipeline.

    Responsibilities:
    - keep DFS memory:
        result[(state_id, action)] = next_state_id
        untried[state_id] = actions not tried yet
        unbacktracked[state_id] = previous states to return to
    - consume the externally computed completion result
    - ask action generator for available actions in a new state
    - decide whether to explore, backtrack, succeed, or fail
    """

    action_generator: ActionGeneratorProtocol = field(
        default_factory=LLMActionGenerator
    )
    heuristic_scorer: ActionHeuristicProtocol = field(
        default_factory=NoOpActionHeuristic
    )

    bound_state_by_id: dict[str, GUIState] = field(default_factory=dict)

    result: dict[tuple[str, GUIAction], str] = field(default_factory=dict)
    untried: dict[str, list[GUIAction]] = field(default_factory=dict)
    unbacktracked: dict[str, list[str]] = field(default_factory=dict)

    state_memory: StateMemory = field(default_factory=StateMemory)

    previous_state_id: str | None = None
    previous_action: GUIAction | None = None

    failure_memory: FailureMemory = field(default_factory=FailureMemory)

    step_count: int = 0
    backtrack_count: int = 0

    def reset(self) -> None:
        self.result.clear()
        self.untried.clear()
        self.unbacktracked.clear()
        self.state_memory.reset()
        self.bound_state_by_id.clear()

        self.previous_state_id = None
        self.previous_action = None

        self.failure_memory.reset()

        self.step_count = 0
        self.backtrack_count = 0

    def next_decision(
        self,
        state: GUIState,
        completion_result: CompletionResult,
        action_generator_context: ActionGenerationContext | None,
        *,
        rescore_cached_frontier: bool = False,
    ) -> DFSDecision:
        """
        Main controller call.

        The runner should call this once for each current observed GUIState.
        """

        self._refresh_saved_actions_for_current_layout(state)

        print(
            "Controller: Current untried length:",
            len(self.untried.get(state.state_id, [])),
        )
        print(
            "Controller: Current unbacktracked length:",
            len(self.unbacktracked.get(state.state_id, [])),
        )
        print("Controller: Current known transitions:", len(self.result))

        self.state_memory.add(state)
        self._record_arrival(state)

        if completion_result.is_complete:
            return self._done_success(
                state=state,
                reason=("goal state reached: " f"{completion_result.reason}"),
                final_answer=completion_result.final_answer,
            )
        if action_generator_context is None:
            raise ValueError(
                "action_generator_context is required " "when the task is incomplete."
            )

        if state.state_id not in self.untried:
            print("Controller: New state id: ", state.state_id)
            print("Controller: Calling action generator...")
            available_actions = self.action_generator.get_available_actions(
                state,
                action_generator_context,
            )

            print(
                "Controller: generated",
                len(available_actions),
                "filtered actions.",
            )

            print(
                "Controller: Filtered actions:",
                [action.to_raw() for action in available_actions],
            )

            prepared_actions = self._prepare_untried_actions(
                state_id=state.state_id,
                actions=available_actions,
            )

            print("Controller: Calling heuristic scorer...")

            scored_actions = self.heuristic_scorer.score_actions(
                state=state,
                actions=tuple(prepared_actions),
                context=action_generator_context,
            )

            self.untried[state.state_id] = [
                scored_action.action for scored_action in scored_actions
            ]

            print(
                "Controller: Heuristic-ordered actions:",
                [
                    (
                        scored_action.action.to_raw(),
                        scored_action.score,
                    )
                    for scored_action in scored_actions
                ],
            )

            self.unbacktracked.setdefault(state.state_id, [])
            
        elif (
            rescore_cached_frontier
            and self.untried[state.state_id]
        ):
            scored_actions = self.heuristic_scorer.score_actions(
                state=state,
                actions=tuple(self.untried[state.state_id]),
                context=action_generator_context,
            )

            self.untried[state.state_id] = [
                item.action for item in scored_actions
            ]

            print(
                "Controller: Re-scored remaining actions after replanning:",
                [
                    (item.action.to_raw(), item.score)
                    for item in scored_actions
                ],
            )

        if self.untried[state.state_id]:
            print("Controller: Untried actions available for state id:", state.state_id)
            print(
                "Controller: Chosen action:", self.untried[state.state_id][0].to_raw()
            )
            action = self.untried[state.state_id].pop(0)

            self._remember_pending_transition(
                state_id=state.state_id,
                action=action,
            )

            self.step_count += 1

            return DFSDecision(
                decision_type=DFSDecisionType.EXPLORE,
                state=state,
                action=action,
                reason="explore untried action",
            )

        target_state = self._pop_backtrack_target(state.state_id)

        if target_state is not None:
            print(
                "Controller: Backtracking from state id:",
                state.state_id,
                "to target state id:",
                target_state.state_id,
            )
            self._record_backtrack_path(state, target_state, action_generator_context)

            self._clear_pending_transition()
            self.backtrack_count += 1

            return DFSDecision(
                decision_type=DFSDecisionType.BACKTRACK,
                state=state,
                target_state=target_state,
                reason=f"state exhausted, backtrack to {target_state.state_id}",
            )

        print(
            "Controller: No untried actions and no backtracking targets for state id:",
            state.state_id,
        )
        self.failure_memory.add_failed_path(
            source_state_id=state.state_id,
            target_state_id=None,
            path_actions=state.path_actions,
            failed_branch_actions=state.path_actions,
            failed_branch_descriptions=tuple(
                record.as_text() for record in action_generator_context.action_history
            ),
            reason="state exhausted and no backtracking target remains",
            step_count=self.step_count,
            backtrack_count=self.backtrack_count,
        )

        return self._done_failure(
            state=state,
            reason="state exhausted and no backtracking target remains",
        )

    def _record_backtrack_path(
        self, state, target_state, action_generator_context: ActionGenerationContext
    ) -> None:
        print("Controller: Saving failed path...")
        # Find the path prefix shared by the current state and the state
        # to which DFS will backtrack.
        common_prefix_length = 0

        for current_action, target_action in zip(
            state.path_actions,
            target_state.path_actions,
        ):
            if current_action != target_action:
                break

            common_prefix_length += 1

        # Only this suffix is being abandoned.
        failed_branch_actions = state.path_actions[common_prefix_length:]

        # The semantic action history is aligned with state.path_actions.
        failed_branch_records = action_generator_context.action_history[
            common_prefix_length:
        ]

        self.failure_memory.add_failed_path(
            source_state_id=state.state_id,
            target_state_id=target_state.state_id,
            path_actions=state.path_actions,
            failed_branch_actions=failed_branch_actions,
            failed_branch_descriptions=tuple(
                record.as_text() for record in failed_branch_records
            ),
            reason="state exhausted",
            step_count=self.step_count,
            backtrack_count=self.backtrack_count,
        )

    def _record_arrival(self, current_state: GUIState) -> None:
        """
        Records the transition caused by the previously selected exploration action.

        Equivalent to:
            result[s, a] = s'

        Important:
            Backtracking itself is not an action here.
            So reset-and-replay must not create a result transition.
        """

        if self.previous_state_id is None or self.previous_action is None:
            return

        transition = (self.previous_state_id, self.previous_action)

        if transition not in self.result:
            self.result[transition] = current_state.state_id

        if current_state.state_id != self.previous_state_id:
            self.unbacktracked.setdefault(current_state.state_id, [])

            if self.previous_state_id not in self.unbacktracked[current_state.state_id]:
                self.unbacktracked[current_state.state_id].insert(
                    0,
                    self.previous_state_id,
                )

        self._clear_pending_transition()

    def _refresh_saved_actions_for_current_layout(
        self,
        state: GUIState,
    ) -> None:
        """
        Rebind remaining saved actions when the same logical state is
        observed with a different accessibility-element ordering.

        The state_id may be equal because table rows are sorted only in the
        canonical hashing representation. The real observation and its agent
        IDs may still have a different order.
        """
        previous_state = self.bound_state_by_id.get(state.state_id)

        if previous_state is None:
            self.bound_state_by_id[state.state_id] = state
            return

        if not self._element_layout_changed(
            previous_state,
            state,
        ):
            # Keep the latest browser-ID mapping even when agent layout
            # did not change.
            self.bound_state_by_id[state.state_id] = state
            return

        print(
            "Controller: Same state ID reached with " "different element ordering:",
            state.state_id,
        )

        saved_actions = self.untried.get(state.state_id)

        if saved_actions is not None:
            rebound_actions = self._rebind_actions(
                actions=saved_actions,
                old_state=previous_state,
                new_state=state,
            )

            self.untried[state.state_id] = rebound_actions

            print(
                "Controller: Rebound",
                len(rebound_actions),
                "of",
                len(saved_actions),
                "remaining actions.",
            )

        self.bound_state_by_id[state.state_id] = state

    def _element_layout_changed(
        self,
        old_state: GUIState,
        new_state: GUIState,
    ) -> bool:
        """
        Detect whether stable agent IDs may now refer to different elements.

        Browser IDs are intentionally ignored because the action binder already
        handles changes in browser IDs.
        """
        return self._element_layout_signature(
            old_state
        ) != self._element_layout_signature(new_state)

    def _element_layout_signature(
        self,
        state: GUIState,
    ) -> tuple[tuple[str, str], ...]:
        """
        Represent the sequence of semantic elements in accessibility-tree order.

        A table-row reorder changes this sequence, while changing Chromium
        browser IDs does not.
        """
        signature: list[tuple[str, str]] = []

        for element_id in state.element_ids:
            element = state.elements.get(element_id)

            if element is None:
                continue

            signature.append(
                (
                    canonical_element_role(element.role),
                    normalize_element_text(element.name),
                )
            )

        return tuple(signature)

    def _rebind_actions(
        self,
        actions: list[GUIAction],
        old_state: GUIState,
        new_state: GUIState,
    ) -> list[GUIAction]:
        rebound_actions: list[GUIAction] = []
        seen_raw: set[str] = set()

        for action in actions:
            try:
                rebound_action = rebind_action(
                    action=action,
                    old_state=old_state,
                    new_state=new_state,
                )
            except ActionRebindingError as exc:
                print(
                    "Controller: Could not safely rebind action:",
                    action.to_raw(),
                    exc,
                )
                continue

            if rebound_action.raw in seen_raw:
                continue

            rebound_actions.append(rebound_action)
            seen_raw.add(rebound_action.raw)

        return rebound_actions

    def _prepare_untried_actions(
        self,
        state_id: str,
        actions: list[GUIAction | str],
    ) -> list[GUIAction]:
        prepared: list[GUIAction] = []
        seen_raw_actions: set[str] = set()
        print("Controller: Preparing untried actions for state id:", state_id)
        for action in actions:
            gui_action = self._ensure_gui_action(action)

            if self._is_excluded_exploration_action(gui_action):
                print("Controller: Excluding action from untried:", gui_action.to_raw())
                continue

            if gui_action.raw in seen_raw_actions:
                print("Controller: Skipping duplicate action:", gui_action.to_raw())
                continue

            if (state_id, gui_action) in self.result:
                print(
                    "Controller: Skipping already executed action:", gui_action.to_raw()
                )
                continue

            prepared.append(gui_action)
            seen_raw_actions.add(gui_action.raw)
        print(
            "Controller: Prepared",
            len(prepared),
            "untried actions for state id:",
            state_id,
        )
        return prepared

    def _ensure_gui_action(self, action: GUIAction | str) -> GUIAction:
        if isinstance(action, GUIAction):
            return action

        return GUIAction.from_raw(action)

    def _is_excluded_exploration_action(self, action: GUIAction) -> bool:
        """
        These are real WebArena actions, but we do not use them as normal DFS
        exploration branches.

        Backtracking is handled by BACKTRACK decision + reset/replay.
        """

        raw = action.to_raw()

        if raw in {"go_back", "go_forward"}:
            return True

        if raw.startswith("stop"):
            return True

        return False

    def _pop_backtrack_target(self, state_id: str) -> GUIState | None:
        targets = self.unbacktracked.get(state_id, [])

        while targets:
            target_state_id = targets.pop(0)
            target_state = self.state_memory.get(target_state_id)

            if target_state is not None:
                return target_state

        return None

    def _remember_pending_transition(
        self,
        state_id: str,
        action: GUIAction,
    ) -> None:
        self.previous_state_id = state_id
        self.previous_action = action

    def _clear_pending_transition(self) -> None:
        self.previous_state_id = None
        self.previous_action = None

    def _done_success(
        self,
        state: GUIState,
        reason: str,
        final_answer: str | None = None,
    ) -> DFSDecision:
        self._clear_pending_transition()

        return DFSDecision(
            decision_type=DFSDecisionType.DONE_SUCCESS,
            state=state,
            reason=reason,
            final_answer=final_answer,
        )

    def _done_failure(self, state: GUIState, reason: str) -> DFSDecision:
        self._clear_pending_transition()

        return DFSDecision(
            decision_type=DFSDecisionType.DONE_FAILURE,
            state=state,
            reason=reason,
        )

    def get_untried_count(self, state_id: str) -> int:
        return len(self.untried.get(state_id, []))

    def get_unbacktracked_count(self, state_id: str) -> int:
        return len(self.unbacktracked.get(state_id, []))

    def num_known_transitions(self) -> int:
        return len(self.result)

    def num_known_states(self) -> int:
        return self.state_memory.num_states()
