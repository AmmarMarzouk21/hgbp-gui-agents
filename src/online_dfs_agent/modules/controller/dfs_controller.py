from __future__ import annotations

import re

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import (
    GUIElement,
    GUIState,
)
from online_dfs_agent.modules.memory.state_memory import StateMemory
from online_dfs_agent.modules.memory.failure_memory import FailureMemory
from online_dfs_agent.modules.completion.completion_context import CompletionContext
from online_dfs_agent.modules.completion.completion_detector import CompletionResult, LLMCompletionDetector, CompletionDetectorProtocol
from online_dfs_agent.modules.actions.actions_generator import ActionGeneratorProtocol, LLMActionGenerator
from online_dfs_agent.modules.actions.action_generator_context import ActionGenerationContext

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
    - ask completion detector whether current state is goal
    - ask action generator for available actions in a new state
    - decide whether to explore, backtrack, succeed, or fail
    """

    completion_detector: CompletionDetectorProtocol = field(
        default_factory=LLMCompletionDetector
    )
    action_generator: ActionGeneratorProtocol = field(
        default_factory=LLMActionGenerator
    )
    
    bound_state_by_id: dict[str, GUIState] = field(
        default_factory=dict
    )

    result: dict[tuple[str, GUIAction], str] = field(default_factory=dict)
    untried: dict[str, list[GUIAction]] = field(default_factory=dict)
    unbacktracked: dict[str, list[str]] = field(default_factory=dict)
    
    state_memory: StateMemory = field(default_factory=StateMemory)

    previous_state_id: str | None = None
    previous_action: GUIAction | None = None
    
    failure_memory: FailureMemory = field(default_factory=FailureMemory)

    step_count: int = 0
    backtrack_count: int = 0
    
    last_completion_result: CompletionResult | None = None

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

    def next_decision(self, state: GUIState, 
                      completion_context: CompletionContext,
                      action_generator_context: ActionGenerationContext
                      ) -> DFSDecision:
        """
        Main controller call.

        The runner should call this once for each current observed GUIState.
        """
        
        self._refresh_saved_actions_for_current_layout(
            state
        )

        
        print("Controller: Current untried length:", len(self.untried.get(state.state_id, [])))
        print("Controller: Current unbacktracked length:", len(self.unbacktracked.get(state.state_id, [])))
        print("Controller: Current known transitions:", len(self.result))

        self.state_memory.add(state)        
        self._record_arrival(state)
        
        print("Controller: Called completion detector...")
        completion_result = self.completion_detector.detect(completion_context)
        self.last_completion_result = completion_result
        print("Controller: Completion Detector Result: ", completion_result)

        if completion_result.is_complete:
            return self._done_success(
                state=state,
                reason=(
                    "goal state reached: "
                    f"{completion_result.reason}"
                ),
                final_answer=completion_result.final_answer,
            )

        if state.state_id not in self.untried:
            print("Controller: New state id: ", state.state_id)
            print("Controller: Calling action generator...")
            available_actions = self.action_generator.get_available_actions(state, action_generator_context)
            print("Controller: generated", len(available_actions), "filtered actions.")
            print("Controller: Available actions:", [a.to_raw() for a in available_actions])
            self.untried[state.state_id] = self._prepare_untried_actions(
                state_id=state.state_id,
                actions=available_actions,
            )

            self.unbacktracked.setdefault(state.state_id, [])

        if self.untried[state.state_id]:
            print("Controller: Untried actions available for state id:", state.state_id)
            print("Controller: Chosen action:", self.untried[state.state_id][0].to_raw())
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
            print("Controller: Backtracking from state id:", state.state_id, "to target state id:", target_state.state_id)
            self._record_backtrack_path(state, target_state, action_generator_context)
            
            self._clear_pending_transition()
            self.backtrack_count += 1

            return DFSDecision(
                decision_type=DFSDecisionType.BACKTRACK,
                state=state,
                target_state=target_state,
                reason=f"state exhausted, backtrack to {target_state.state_id}",
            )


        print("Controller: No untried actions and no backtracking targets for state id:", state.state_id)
        self.failure_memory.add_failed_path(
            source_state_id=state.state_id,
            target_state_id=None,
            path_actions=state.path_actions,
            failed_branch_actions=state.path_actions,
            failed_branch_descriptions=tuple(
                record.as_text()
                for record in action_generator_context.action_history
            ),
            reason="state exhausted and no backtracking target remains",
            step_count=self.step_count,
            backtrack_count=self.backtrack_count,
        )
                
        return self._done_failure(
            state=state,
            reason="state exhausted and no backtracking target remains",
        )

    def _record_backtrack_path(self, 
                               state, 
                               target_state,                       
                               action_generator_context: ActionGenerationContext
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
        failed_branch_actions = state.path_actions[
            common_prefix_length:
        ]

        # The semantic action history is aligned with state.path_actions.
        failed_branch_records = (
            action_generator_context.action_history[
                common_prefix_length:
            ]
        )

        self.failure_memory.add_failed_path(
            source_state_id=state.state_id,
            target_state_id=target_state.state_id,
            path_actions=state.path_actions,
            failed_branch_actions=failed_branch_actions,
            failed_branch_descriptions=tuple(
                record.as_text()
                for record in failed_branch_records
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
        previous_state = self.bound_state_by_id.get(
            state.state_id
        )

        if previous_state is None:
            self.bound_state_by_id[
                state.state_id
            ] = state
            return

        if not self._element_layout_changed(
            previous_state,
            state,
        ):
            # Keep the latest browser-ID mapping even when agent layout
            # did not change.
            self.bound_state_by_id[
                state.state_id
            ] = state
            return

        print(
            "Controller: Same state ID reached with "
            "different element ordering:",
            state.state_id,
        )

        saved_actions = self.untried.get(
            state.state_id
        )

        if saved_actions is not None:
            rebound_actions = self._rebind_actions(
                actions=saved_actions,
                old_state=previous_state,
                new_state=state,
            )

            self.untried[
                state.state_id
            ] = rebound_actions

            print(
                "Controller: Rebound",
                len(rebound_actions),
                "of",
                len(saved_actions),
                "remaining actions.",
            )

        self.bound_state_by_id[
            state.state_id
        ] = state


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
        return (
            self._element_layout_signature(
                old_state
            )
            != self._element_layout_signature(
                new_state
            )
        )


    def _element_layout_signature(
        self,
        state: GUIState,
    ) -> tuple[tuple[str, str], ...]:
        """
        Represent the sequence of semantic elements in accessibility-tree order.

        A table-row reorder changes this sequence, while changing Chromium
        browser IDs does not.
        """
        signature: list[
            tuple[str, str]
        ] = []

        for element_id in state.element_ids:
            element = state.elements.get(
                element_id
            )

            if element is None:
                continue

            signature.append(
                (
                    self._canonical_element_role(
                        element.role
                    ),
                    self._normalize_element_text(
                        element.name
                    ),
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
            rebound_action = self._rebind_action(
                action=action,
                old_state=old_state,
                new_state=new_state,
            )

            if rebound_action is None:
                print(
                    "Controller: Could not safely rebind action:",
                    action.to_raw(),
                )
                continue

            if rebound_action.raw in seen_raw:
                continue

            rebound_actions.append(
                rebound_action
            )
            seen_raw.add(
                rebound_action.raw
            )

        return rebound_actions


    def _rebind_action(
        self,
        action: GUIAction,
        old_state: GUIState,
        new_state: GUIState,
    ) -> GUIAction | None:
        """
        Replace an action's old agent element ID with the ID of the same
        semantic element in the current observation.
        """
        if action.element_id is None:
            return action

        try:
            old_element_id = int(
                action.element_id
            )
        except (TypeError, ValueError):
            return None

        old_element = old_state.elements.get(
            old_element_id
        )

        if old_element is None:
            return None

        old_role = self._canonical_element_role(
            old_element.role
        )
        old_name = self._normalize_element_text(
            old_element.name
        )

        candidates: list[GUIElement] = []

        for new_element in new_state.elements.values():
            new_role = self._canonical_element_role(
                new_element.role
            )
            new_name = self._normalize_element_text(
                new_element.name
            )

            if (
                new_role == old_role
                and new_name == old_name
            ):
                candidates.append(
                    new_element
                )

        if not candidates:
            return None

        if len(candidates) > 1:
            candidates = (
                self._disambiguate_element_candidates(
                    old_element=old_element,
                    old_state=old_state,
                    candidates=candidates,
                    new_state=new_state,
                )
            )

        if len(candidates) != 1:
            print(
                "Controller: Ambiguous action target:",
                action.to_raw(),
                "role=",
                old_role,
                "name=",
                repr(old_name),
                "matches=",
                len(candidates),
            )
            return None

        new_element_id = candidates[
            0
        ].element_id

        rebound_raw = re.sub(
            r"^([a-z_]+\s+\[)\d+(\])",
            rf"\g<1>{new_element_id}\2",
            action.to_raw(),
            count=1,
        )

        if rebound_raw == action.to_raw():
            # The ID may already be correct.
            return action

        try:
            return GUIAction.from_raw(
                rebound_raw
            )
        except Exception as exc:
            print(
                "Controller: Failed to rebuild action:",
                rebound_raw,
                exc,
            )
            return None   
        
    def _disambiguate_element_candidates(
        self,
        old_element: GUIElement,
        old_state: GUIState,
        candidates: list[GUIElement],
        new_state: GUIState,
    ) -> list[GUIElement]:
        """
        Resolve duplicate role/name elements using only lightweight structural
        context.

        First use the nearest named table row. If that is unavailable, use the
        named ancestor path. Complete row contents are not stored.
        """
        old_row_name = self._nearest_named_row(
            element=old_element,
            state=old_state,
        )

        if old_row_name:
            row_matches = [
                candidate
                for candidate in candidates
                if self._nearest_named_row(
                    element=candidate,
                    state=new_state,
                )
                == old_row_name
            ]

            if len(row_matches) == 1:
                return row_matches

            if row_matches:
                candidates = row_matches

        old_ancestor_path = (
            self._named_ancestor_path(
                element=old_element,
                state=old_state,
            )
        )

        path_matches = [
            candidate
            for candidate in candidates
            if self._named_ancestor_path(
                element=candidate,
                state=new_state,
            )
            == old_ancestor_path
        ]

        if path_matches:
            return path_matches

        return candidates


    def _nearest_named_row(
        self,
        element: GUIElement,
        state: GUIState,
    ) -> str | None:
        current: GUIElement | None = element

        while current is not None:
            role = self._canonical_element_role(
                current.role
            )

            if role == "tablerow":
                return self._row_identifier(
                    row=current,
                    state=state,
                )

            if current.parent_id is None:
                return None

            current = state.elements.get(
                current.parent_id
            )

        return None


    def _row_identifier(
        self,
        row: GUIElement,
        state: GUIState,
    ) -> str | None:
        """
        Build a temporary identifier from meaningful names inside the row.

        It is calculated only when rebinding ambiguous elements and is not
        permanently stored with every action.
        """
        names: list[str] = []
        pending = list(row.children_ids)

        while pending:
            child_id = pending.pop(0)
            child = state.elements.get(child_id)

            if child is None:
                continue

            name = self._normalize_element_text(
                child.name
            )

            if name and name not in names:
                names.append(name)

            pending.extend(child.children_ids)

        if not names:
            return None

        return " | ".join(names)


    def _named_ancestor_path(
        self,
        element: GUIElement,
        state: GUIState,
        max_depth: int = 5,
    ) -> tuple[tuple[str, str], ...]:
        """
        Return a small stable structural context for duplicate elements.
        """
        path: list[
            tuple[str, str]
        ] = []

        parent_id = element.parent_id

        while (
            parent_id is not None
            and len(path) < max_depth
        ):
            parent = state.elements.get(
                parent_id
            )

            if parent is None:
                break

            parent_role = (
                self._canonical_element_role(
                    parent.role
                )
            )
            parent_name = (
                self._normalize_element_text(
                    parent.name
                )
            )

            if parent_name:
                path.append(
                    (
                        parent_role,
                        parent_name,
                    )
                )

            parent_id = parent.parent_id

        return tuple(path)


    @staticmethod
    def _normalize_element_text(
        value: str,
    ) -> str:
        return re.sub(
            r"\s+",
            " ",
            value,
        ).strip().casefold()


    @staticmethod
    def _canonical_element_role(
        role: str,
    ) -> str:
        normalized_role = role.strip().casefold()

        role_mapping = {
            "row": "tablerow",
            "tablerow": "tablerow",
            "layouttablerow": "tablerow",

            "cell": "tablecell",
            "gridcell": "tablecell",
            "layouttablecell": "tablecell",
            "columnheader": "tablecell",
            "rowheader": "tablecell",
        }

        return role_mapping.get(
            normalized_role,
            normalized_role,
        )     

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
                print("Controller: Skipping already executed action:", gui_action.to_raw())
                continue

            prepared.append(gui_action)
            seen_raw_actions.add(gui_action.raw)
        print("Controller: Prepared", len(prepared), "untried actions for state id:", state_id)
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