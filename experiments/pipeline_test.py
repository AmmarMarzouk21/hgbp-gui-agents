# experiments/full_pipeline_real_test.py

from __future__ import annotations

import sys
from pathlib import Path

from browser_env import ScriptBrowserEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from online_dfs_agent.env.webarena_adapter import WebArenaAdapter
from online_dfs_agent.modules.actions.action_generator_context import ActionGenerationContext
from online_dfs_agent.modules.actions.actions_generator import LLMActionGenerator
from online_dfs_agent.modules.completion.completion_context import CompletionContext
from online_dfs_agent.modules.completion.completion_detector import LLMCompletionDetector
from online_dfs_agent.modules.controller.dfs_controller import DFSDecision, OnlineDFSController
from online_dfs_agent.modules.execution.executor import ExecutionMode, ExecutionResult, Executor
from online_dfs_agent.modules.memory.episode_trace import EpisodeTrace
from online_dfs_agent.modules.memory.execution_memory import ExecutionMemory
from online_dfs_agent.modules.planning.planner import LLMPlanner
from online_dfs_agent.modules.planning.task_plan import TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIState
from online_dfs_agent.modules.state.state_observer import StateObserver


TASK_CONFIG = str(REPO_ROOT / "experiments" / "shopping_admin_local.json")

TASK_INSTRUCTION = (
    "Log into the Magento Admin page using username admin and password admin1234. "
    "The task is complete when the admin dashboard or authenticated admin area is visible."
)

MAX_DFS_DECISIONS = 20


def make_env() -> ScriptBrowserEnv:
    return ScriptBrowserEnv(
        headless=False,
        observation_type="accessibility_tree",
        current_viewport_only=True,
        viewport_size={"width": 1280, "height": 720},
        sleep_after_execution=1.0,
    )


def build_completion_context(
    task_instruction: str,
    state: GUIState,
    execution_memory: ExecutionMemory,
    plan: TaskPlan,
) -> CompletionContext:
    return CompletionContext(
        task_instruction=task_instruction,
        current_state=state,
        action_history=execution_memory.action_history(),
        observation_history=execution_memory.observation_history(),
        plan=plan,
    )


def build_action_generation_context(
    task_instruction: str,
    state: GUIState,
    execution_memory: ExecutionMemory,
    controller: OnlineDFSController,
    plan: TaskPlan,
) -> ActionGenerationContext:
    return ActionGenerationContext(
        task_instruction=task_instruction,
        current_state=state,
        action_history=execution_memory.action_history(),
        observation_history=execution_memory.observation_history(),
        plan=plan,
        failed_paths=tuple(controller.failure_memory.failed_paths),
    )


def update_execution_memory(
    execution_memory: ExecutionMemory,
    execution_result: ExecutionResult,
) -> None:
    """
    ExecutionMemory stores the current real path.

    EXPLORE:
        append the action and the resulting state.

    BACKTRACK_REPLAY:
        reset current path to the replayed target path.

    NO_OP:
        keep memory unchanged.
    """

    if execution_result.mode == ExecutionMode.RESET:
        execution_memory.reset()
        execution_memory.add_state(execution_result.state)
        return

    if execution_result.mode == ExecutionMode.EXPLORE:
        for action in execution_result.executed_actions:
            execution_memory.add_action(action)

        execution_memory.add_state(execution_result.state)
        return

    if execution_result.mode == ExecutionMode.BACKTRACK_REPLAY:
        execution_memory.reset()

        for action in execution_result.executed_actions:
            execution_memory.add_action(action)

        execution_memory.add_state(execution_result.state)
        return

    if execution_result.mode == ExecutionMode.NO_OP:
        return

    raise ValueError(f"Unknown execution mode: {execution_result.mode}")



def main() -> None:

    env = make_env()

    adapter = WebArenaAdapter(env)
    observer = StateObserver()

    episode_trace = EpisodeTrace()
    execution_memory = ExecutionMemory()

    planner = LLMPlanner()
    completion_detector = LLMCompletionDetector()
    action_generator = LLMActionGenerator()

    controller = OnlineDFSController(
        completion_detector=completion_detector,
        action_generator=action_generator,
    )

    executor = Executor(
        adapter=adapter,
        state_observer=observer,
        task_config_path=TASK_CONFIG,
        episode_trace=episode_trace,
    )

    try:
        print("Starting full pipeline test...")
        reset_result = executor.reset_to_initial_state()
        update_execution_memory(
            execution_memory=execution_memory,
            execution_result=reset_result,
        )

        state = reset_result.state

        print("Calling LLM Planner to generate high-level plan...")
        plan = planner.plan(TASK_INSTRUCTION)
        print("Generated Plan:")
        print(plan.as_text())

        for step_index in range(1, MAX_DFS_DECISIONS + 1):
            print("=" * 100)
            print(f"\n--- DFS Decision {step_index} ---")
            print("=" * 100)
            completion_context = build_completion_context(
                task_instruction=TASK_INSTRUCTION,
                state=state,
                execution_memory=execution_memory,
                plan=plan,
            )

            action_generation_context = build_action_generation_context(
                task_instruction=TASK_INSTRUCTION,
                state=state,
                execution_memory=execution_memory,
                controller=controller,
                plan=plan,
            )
            
            print("Current Observation:", state.observation_text[:2000])
            
            print("Calling DFS Controller...")
            decision = controller.next_decision(
                state=state,
                completion_context=completion_context,
                action_generator_context=action_generation_context,
            )
            print("DFS Decision Type:", decision.decision_type)
            print("DFS Decision Action:", decision.action.to_raw() if decision.action else None)
            print("DFS Decision is_done:", decision.is_done)
            print("DFS Decision Target State ID:", decision.target_state.state_id if decision.target_state else None)
            
            print("Executing DFS Decision...")
            execution_result = executor.execute(decision)
            
            print("Execution Result Mode:", execution_result.mode)

            update_execution_memory(
                execution_memory=execution_memory,
                execution_result=execution_result,
            )

            state = execution_result.state


            if decision.is_done:
                print("DFS Controller indicates the task is done. Stopping execution.")
                break

            if execution_result.done:
                print("Execution result indicates the task is done. Stopping execution.")
                break


    finally:
        adapter.close()


if __name__ == "__main__":
    main()