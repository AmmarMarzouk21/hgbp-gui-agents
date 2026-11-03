from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from browser_env import ScriptBrowserEnv

from hgbp_agent.env.webarena_adapter import WebArenaAdapter
from hgbp_agent.evaluation.metrics.run_metrics import (
    RunMetrics,
    finalize_agent_metrics,
    record_backtrack_decision,
    record_execution_metrics,
)
from hgbp_agent.evaluation.webarena.evaluator import evaluate_webarena_run
from hgbp_agent.evaluation.webarena.local_fuzzy_judge import (
    install_webarena_local_judges,
)
from hgbp_agent.modules.actions.action_generator_context import (
    ActionGenerationContext,
)
from hgbp_agent.modules.actions.actions_generator import (
    ActionGeneratorProtocol,
)
from hgbp_agent.modules.completion.completion_context import (
    CompletionContext,
)
from hgbp_agent.modules.completion.completion_detector import (
    CompletionDetectorProtocol,
    CompletionResult,
)
from hgbp_agent.modules.controller.dfs_controller import OnlineDFSController
from hgbp_agent.modules.execution.execution_errors import (
    ReplayError,
)
from hgbp_agent.modules.execution.executor import (
    ExecutionMode,
    ExecutionResult,
    Executor,
)
from hgbp_agent.modules.heuristics.action_heuristic import (
    ActionHeuristicProtocol,
)
from hgbp_agent.modules.memory.episode_trace import EpisodeTrace
from hgbp_agent.modules.memory.execution_memory import ExecutionMemory
from hgbp_agent.modules.planning.planner import LLMPlanner
from hgbp_agent.modules.planning.task_plan import TaskPlan
from hgbp_agent.modules.state.gui_state import GUIState
from hgbp_agent.modules.state.state_observer import StateObserver
from hgbp_agent.modules.tracking.tracker import (
    TrackerContext,
    TrackerProtocol,
    TrackerResult,
    TrackerTransition,
)


@dataclass(frozen=True)
class PipelineRunConfig:
    task_config_path: str
    task_instruction: str
    max_dfs_decisions: int = 50
    task_id: int | None = None
    print_observations: bool = True
    state_hash_size: int = 16
    strip_element_ids_from_state_id: bool = True
    strip_focus_flags: bool = True

    reset_trace_on_backtrack: bool = True
    clear_bookmarks_on_initial_reset: bool = True
    clear_bookmarks_on_backtrack_reset: bool = True
    allow_state_mismatch: bool = True
    state_difference_tolerance: float = 0.05
    
    replanning_enabled: bool = False
    replanning_backtrack_threshold: int = 3
    replanning_action_threshold: int = 10
    max_replans: int = 2


ValidatorStatus = Literal[
    "pass",
    "fail",
    "error",
    "not_run",
]


@dataclass(frozen=True)
class PipelineRunResult:
    task_id: int | None
    task_instruction: str

    agent_completed: bool
    success: bool | None

    final_answer: str | None
    reason: str

    decisions: int
    final_state_id: str
    final_url: str | None

    metrics: RunMetrics

    validator_status: ValidatorStatus = "not_run"
    validator_score: float | None = None
    validator_error: str | None = None


def previous_observation_history(
    *,
    execution_memory: ExecutionMemory,
    current_state: GUIState,
) -> tuple[str, ...]:
    """
    Return observation history excluding the current observation.

    ExecutionMemory contains the current state as its latest state, but
    LLM contexts already receive the current observation separately.
    """
    observations = execution_memory.observation_history()

    if not observations:
        return ()

    current_observation = current_state.observation_text.strip()

    if observations[-1].strip() == current_observation:
        return observations[:-1]

    return observations


def build_completion_context(
    *,
    task_instruction: str,
    state: GUIState,
    execution_memory: ExecutionMemory,
    last_completion_result: CompletionResult | None,
    plan: TaskPlan,
) -> CompletionContext:
    return CompletionContext(
        task_instruction=task_instruction,
        current_state=state,
        action_history=execution_memory.semantic_action_history(),
        observation_history=previous_observation_history(
            execution_memory=execution_memory,
            current_state=state,
        ),
        last_completion_result=last_completion_result,
        plan=plan,
    )


def build_action_generation_context(
    *,
    task_instruction: str,
    state: GUIState,
    execution_memory: ExecutionMemory,
    controller: OnlineDFSController,
    plan: TaskPlan,
    tracker_result: TrackerResult | None,
) -> ActionGenerationContext:
    return ActionGenerationContext(
        task_instruction=task_instruction,
        current_state=state,
        action_history=execution_memory.semantic_action_history(),
        observation_history=previous_observation_history(
            execution_memory=execution_memory,
            current_state=state,
        ),
        plan=plan,
        failed_paths=tuple(controller.failure_memory.failed_paths),
        tracker_result=tracker_result,
    )


def update_execution_memory(
    *,
    execution_memory: ExecutionMemory,
    execution_result: ExecutionResult,
) -> None:
    """
    Keep ExecutionMemory synchronized with the current logical DFS path.
    """

    if execution_result.mode == ExecutionMode.RESET:
        execution_memory.reset()
        execution_memory.add_state(execution_result.state)
        return

    if execution_result.mode == ExecutionMode.EXPLORE:
        if len(execution_result.executed_actions) != len(
            execution_result.executed_action_records
        ):
            raise ValueError(
                "Executed actions and semantic action records "
                "have different lengths."
            )

        for action, record in zip(
            execution_result.executed_actions,
            execution_result.executed_action_records,
        ):
            execution_memory.add_action(
                action=action,
                record=record,
            )

        execution_memory.add_state(execution_result.state)
        return

    if execution_result.mode == ExecutionMode.BACKTRACK_REPLAY:
        execution_memory.reset()

        if len(execution_result.executed_actions) != len(
            execution_result.executed_action_records
        ):
            raise ValueError(
                "Replayed actions and semantic action records "
                "have different lengths."
            )

        for action, record in zip(
            execution_result.executed_actions,
            execution_result.executed_action_records,
        ):
            execution_memory.add_action(
                action=action,
                record=record,
            )

        execution_memory.add_state(execution_result.state)
        return

    if execution_result.mode == ExecutionMode.NO_OP:
        return

    raise ValueError(f"Unknown execution mode: " f"{execution_result.mode}")


def build_tracker_context(
    *,
    task_instruction: str,
    state: GUIState,
    tracker_segment: list[TrackerTransition],
    execution_memory: ExecutionMemory,
    controller: OnlineDFSController,
    plan: TaskPlan,
    previous_result: TrackerResult | None,
    update_reason: str,
) -> TrackerContext:
    return TrackerContext(
        task_instruction=task_instruction,
        current_state=state,
        current_path_history=(execution_memory.semantic_action_history()),
        recent_transitions=tuple(tracker_segment),
        previous_result=previous_result,
        failed_paths=tuple(controller.failure_memory.failed_paths),
        plan=plan,
        update_reason=update_reason,
    )


def run_pipeline(
    *,
    env: ScriptBrowserEnv,
    config: PipelineRunConfig,
    planner: LLMPlanner,
    tracker: TrackerProtocol,
    completion_detector: CompletionDetectorProtocol,
    action_generator: ActionGeneratorProtocol,
    heuristic_scorer: ActionHeuristicProtocol,
    plan: TaskPlan | None = None,
) -> PipelineRunResult:
    """
    Run one WebArena task using the current online DFS pipeline.

    Supply a plan for controlled experiments. When plan is None, the LLM
    planner creates one from the initial state.
    """
    adapter = WebArenaAdapter(env)
    observer = StateObserver(
        hash_size=config.state_hash_size,
        strip_element_ids_from_state_id=(config.strip_element_ids_from_state_id),
        strip_focus_flags=(config.strip_focus_flags),
    )
    episode_trace = EpisodeTrace()
    execution_memory = ExecutionMemory()

    install_webarena_local_judges(planner.llm_client)

    controller = OnlineDFSController(
        action_generator=action_generator,
        heuristic_scorer=heuristic_scorer,
    )

    executor = Executor(
        adapter=adapter,
        state_observer=observer,
        task_config_path=(config.task_config_path),
        episode_trace=episode_trace,
        reset_trace_on_backtrack=(config.reset_trace_on_backtrack),
        state_difference_tolerance=(config.state_difference_tolerance),
        clear_bookmarks_on_initial_reset=(config.clear_bookmarks_on_initial_reset),
        clear_bookmarks_on_backtrack_reset=(config.clear_bookmarks_on_backtrack_reset),
        allow_state_mismatch=(config.allow_state_mismatch)
    )

    try:
        print("Starting full pipeline run...")
        print("Task ID: ", config.task_id)
        print("LLM Client Model:", planner.llm_client.model)

        metrics = RunMetrics()

        reset_result = executor.reset_to_initial_state()
        update_execution_memory(
            execution_memory=execution_memory,
            execution_result=reset_result,
        )
        state = reset_result.state

        agent_start_time = time.perf_counter()

        if plan is None:
            print("Calling LLM Planner to generate high-level plan...")
            plan = planner.plan(
                task_instruction=config.task_instruction,
                initial_observation=state.observation_text,
                initial_url=state.url,
            )
        else:
            print("Using supplied high-level plan...")

        print("TASK:", config.task_instruction)
        print("Generated Plan:")
        print(plan.as_text())

        tracker_result: TrackerResult | None = None

        tracker_segment: list[TrackerTransition] = []

        force_tracker_update = False

        last_completion_result: CompletionResult | None = None
        
        replans_done = 0
        last_replan_backtrack_count = 0
        last_replan_action_count = 0

        for decision_index in range(1, config.max_dfs_decisions + 1):
            print("=" * 100)
            print(f"\n--- DFS Decision {decision_index} ---")
            print("=" * 100)
            
            if config.print_observations:
                print("Current Observation:", state.observation_text)

            completion_context = build_completion_context(
                task_instruction=config.task_instruction,
                state=state,
                execution_memory=execution_memory,
                last_completion_result=last_completion_result,
                plan=plan,
            )

            print("Calling Completion Detector...")

            completion_result = completion_detector.detect(completion_context)

            last_completion_result = completion_result

            print(
                "Completion Detector Result:",
                completion_result,
            )

            action_generation_context = None

            if not completion_result.is_complete:
                backtrack_limit_reached = (
                    controller.backtrack_count - last_replan_backtrack_count
                    >= config.replanning_backtrack_threshold
                )
                action_limit_reached = (
                    controller.step_count - last_replan_action_count
                    >= config.replanning_action_threshold
                )

                should_update_tracker = (
                    force_tracker_update
                    or len(tracker_segment) >= tracker.update_interval_actions
                    or (
                        config.replanning_enabled
                        and replans_done < config.max_replans
                        and (backtrack_limit_reached or action_limit_reached)
                    )
                )

                if should_update_tracker:
                    update_reason = "backtrack" if force_tracker_update else "periodic"

                    print(
                        "Calling Tracker...",
                        f"reason={update_reason}",
                        f"transitions={len(tracker_segment)}",
                    )

                    tracker_context = build_tracker_context(
                        task_instruction=config.task_instruction,
                        state=state,
                        tracker_segment=tracker_segment,
                        execution_memory=execution_memory,
                        controller=controller,
                        plan=plan,
                        previous_result=tracker_result,
                        update_reason=update_reason,
                    )

                    tracker_result = tracker.track(tracker_context)

                    print(
                        "Tracker Result:",
                        tracker_result,
                    )

                    tracker_segment.clear()
                    force_tracker_update = False
                    
                tracker_requests_revision = (
                    should_update_tracker
                    and tracker_result is not None
                    and tracker_result.plan_needs_revision
                )

                if (
                    config.replanning_enabled
                    and should_update_tracker
                    and replans_done < config.max_replans
                    and (
                        tracker_requests_revision
                        or backtrack_limit_reached
                        or action_limit_reached
                    )
                ):
                    replans_done += 1
                    metrics.replanning_attempts += 1

                    if tracker_requests_revision:
                        metrics.replanning_trigger_tracker += 1
                    if backtrack_limit_reached:
                        metrics.replanning_trigger_backtracks += 1
                    if action_limit_reached:
                        metrics.replanning_trigger_actions += 1

                    last_replan_backtrack_count = controller.backtrack_count
                    last_replan_action_count = controller.step_count

                    triggers = [
                        name for name, triggered in (
                            ("tracker", tracker_requests_revision),
                            ("backtracks", backtrack_limit_reached),
                            ("actions", action_limit_reached),
                        ) if triggered
                    ]
                    print("Replanning triggered by:", ", ".join(triggers))

                    recent_failures = controller.failure_memory.failed_paths[-3:]

                    failed_paths_text = "\n".join(
                        f"- {record.reason}: "
                        + "; ".join(
                            record.failed_branch_descriptions[-4:]
                            or tuple(
                                action.to_raw()
                                for action in record.failed_branch_actions[-4:]
                            )
                        )
                        for record in recent_failures
                    ) or "None."

                    replanning_context = (
                        f"Trigger: {', '.join(triggers)}\n\n"
                        f"Previous plan:\n{plan.as_text()}\n\n"
                        f"Tracker assessment:\n"
                        f"{tracker_result.as_text() if tracker_result else 'Unavailable'}\n\n"
                        f"Recently failed branches:\n{failed_paths_text}"
                    )

                    try:
                        revised_plan = planner.plan(
                            task_instruction=config.task_instruction,
                            initial_observation=state.observation_text,
                            initial_url=state.url,
                            replanning_context=replanning_context,
                        )
                    except (ValueError, TypeError) as exc:
                        print("Replanning failed; retaining previous plan:", exc)
                    else:
                        if revised_plan.as_text() != plan.as_text():
                            plan = revised_plan
                            metrics.replanning_changes += 1
                            invalidated = controller.invalidate_action_cache()
                            metrics.replanning_frontier_invalidations += 1
                            metrics.replanning_states_invalidated += invalidated

                            print("Updated plan:")
                            print(plan.as_text())
                            print("Invalidated cached action frontiers:", invalidated)
                        else:
                            print("Replanning retained the plan and cached actions.")

                action_generation_context = build_action_generation_context(
                    task_instruction=config.task_instruction,
                    state=state,
                    execution_memory=execution_memory,
                    controller=controller,
                    plan=plan,
                    tracker_result=tracker_result,
                )

            print("Calling DFS Controller...")
            decision = controller.next_decision(
                state=state,
                completion_result=completion_result,
                action_generator_context=action_generation_context,
            )
            record_backtrack_decision(
                metrics=metrics,
                decision=decision,
            )

            print("DFS Decision Type:", decision.decision_type)
            print(
                "DFS Decision Action:",
                decision.action.to_raw() if decision.action else None,
            )
            print("DFS Decision is_done:", decision.is_done)
            print(
                "DFS Decision Target State ID:",
                decision.target_state.state_id if decision.target_state else None,
            )

            if decision.is_done:
                print("DFS Controller indicates the task is done.")

                if not decision.is_success:
                    print(
                        "Controller ended in failure; " "skipping WebArena validator."
                    )

                    finalize_agent_metrics(
                        metrics=metrics,
                        controller=controller,
                        agent_start_time=agent_start_time,
                        agent_end_time=time.perf_counter(),
                        final_state=state,
                    )

                    return PipelineRunResult(
                        task_id=config.task_id,
                        task_instruction=config.task_instruction,
                        agent_completed=False,
                        success=False,
                        final_answer=decision.final_answer,
                        reason=decision.reason,
                        decisions=decision_index,
                        final_state_id=state.state_id,
                        final_url=state.url,
                        metrics=metrics,
                        validator_status="not_run",
                        validator_score=None,
                        validator_error=None,
                    )

                agent_end_time = time.perf_counter()

                finalize_agent_metrics(
                    metrics=metrics,
                    controller=controller,
                    agent_start_time=agent_start_time,
                    agent_end_time=agent_end_time,
                    final_state=state,
                )

                print("Running local WebArena validator...")

                # Save these before validation because some WebArena
                # evaluators may navigate the live browser.
                final_state_id = state.state_id
                final_url = state.url

                evaluation_result = evaluate_webarena_run(
                    adapter=adapter,
                    episode_trace=episode_trace,
                    final_answer=decision.final_answer,
                )

                metrics.evaluation_runtime_seconds = evaluation_result.runtime_seconds

                if evaluation_result.error is not None:
                    print(
                        "WebArena validator error:",
                        evaluation_result.error,
                    )

                    return PipelineRunResult(
                        task_id=config.task_id,
                        task_instruction=config.task_instruction,
                        agent_completed=True,
                        success=None,
                        final_answer=decision.final_answer,
                        reason=decision.reason,
                        decisions=decision_index,
                        final_state_id=final_state_id,
                        final_url=final_url,
                        metrics=metrics,
                        validator_status="error",
                        validator_score=None,
                        validator_error=evaluation_result.error,
                    )

                validator_score = evaluation_result.score

                if validator_score is None:
                    validator_error = "WebArena validator returned no score."

                    print(
                        "WebArena validator error:",
                        validator_error,
                    )

                    return PipelineRunResult(
                        task_id=config.task_id,
                        task_instruction=config.task_instruction,
                        agent_completed=True,
                        success=None,
                        final_answer=decision.final_answer,
                        reason=decision.reason,
                        decisions=decision_index,
                        final_state_id=final_state_id,
                        final_url=final_url,
                        metrics=metrics,
                        validator_status="error",
                        validator_score=None,
                        validator_error=validator_error,
                    )

                validator_success = validator_score == 1.0

                validator_status: ValidatorStatus = (
                    "pass" if validator_success else "fail"
                )

                print(
                    "WebArena validator score:",
                    validator_score,
                )
                print(
                    "WebArena validator result:",
                    validator_status.upper(),
                )

                return PipelineRunResult(
                    task_id=config.task_id,
                    task_instruction=config.task_instruction,
                    agent_completed=True,
                    success=validator_success,
                    final_answer=decision.final_answer,
                    reason=decision.reason,
                    decisions=decision_index,
                    final_state_id=final_state_id,
                    final_url=final_url,
                    metrics=metrics,
                    validator_status=validator_status,
                    validator_score=validator_score,
                    validator_error=None,
                )

            print("Executing DFS Decision...")

            previous_state = state
            execution_start_time = time.perf_counter()
            try:
                execution_result = executor.execute(decision)

            except ReplayError as exc:
                metrics.replay_failures += 1

                if exc.reset_performed:
                    metrics.recovery_reset_count += 1

                metrics.replay_actions += exc.replayed_action_count

                if decision.is_backtrack:
                    metrics.recovery_runtime_seconds += (
                        time.perf_counter() - execution_start_time
                    )

                finalize_agent_metrics(
                    metrics=metrics,
                    controller=controller,
                    agent_start_time=agent_start_time,
                    agent_end_time=time.perf_counter(),
                    final_state=exc.state,
                )

                print(
                    "Backtracking replay failed:",
                    str(exc),
                )

                return PipelineRunResult(
                    task_id=config.task_id,
                    task_instruction=config.task_instruction,
                    agent_completed=False,
                    success=False,
                    final_answer=None,
                    reason=("Backtracking replay failed: " f"{exc}"),
                    decisions=decision_index,
                    final_state_id=exc.state.state_id,
                    final_url=exc.state.url,
                    metrics=metrics,
                    validator_status="not_run",
                    validator_score=None,
                    validator_error=None,
                )

            if execution_result.mode == ExecutionMode.BACKTRACK_REPLAY:
                metrics.recovery_runtime_seconds += (
                    time.perf_counter() - execution_start_time
                )
            record_execution_metrics(
                metrics=metrics,
                execution_result=execution_result,
            )

            print(
                "Execution Result Mode:",
                execution_result.mode,
            )

            update_execution_memory(
                execution_memory=execution_memory,
                execution_result=execution_result,
            )

            state = execution_result.state

            if execution_result.mode == ExecutionMode.EXPLORE:
                if execution_result.executed_action_records:
                    tracker_segment.append(
                        TrackerTransition(
                            previous_state=previous_state,
                            action=(execution_result.executed_action_records[-1]),
                            resulting_state=state,
                        )
                    )

            elif execution_result.mode == ExecutionMode.BACKTRACK_REPLAY:
                force_tracker_update = True

            if execution_result.done:
                finalize_agent_metrics(
                    metrics=metrics,
                    controller=controller,
                    agent_start_time=agent_start_time,
                    agent_end_time=time.perf_counter(),
                    final_state=state,
                )
                return PipelineRunResult(
                    task_id=config.task_id,
                    task_instruction=config.task_instruction,
                    agent_completed=False,
                    success=False,
                    final_answer=None,
                    reason=(
                        "WebArena environment terminated or truncated "
                        "before controller completion"
                    ),
                    decisions=decision_index,
                    final_state_id=state.state_id,
                    final_url=state.url,
                    metrics=metrics,
                    validator_status="not_run",
                    validator_score=None,
                    validator_error=None,
                )

        finalize_agent_metrics(
            metrics=metrics,
            controller=controller,
            agent_start_time=agent_start_time,
            agent_end_time=time.perf_counter(),
            final_state=state,
        )
        return PipelineRunResult(
            task_id=config.task_id,
            task_instruction=config.task_instruction,
            agent_completed=False,
            success=False,
            final_answer=None,
            reason=("Maximum DFS decisions reached: " f"{config.max_dfs_decisions}"),
            decisions=config.max_dfs_decisions,
            final_state_id=state.state_id,
            final_url=state.url,
            metrics=metrics,
            validator_status="not_run",
            validator_score=None,
            validator_error=None,
        )
    finally:
        adapter.close()
