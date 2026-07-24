import sys
from pathlib import Path
import json
from dataclasses import asdict, dataclass
import time

from browser_env import ScriptBrowserEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from online_dfs_agent.env.webarena_adapter import WebArenaAdapter
from online_dfs_agent.modules.actions.action_generator_context import ActionGenerationContext
from online_dfs_agent.modules.actions.actions_generator import LLMActionGenerator, ACTIONS_PROMPT
from online_dfs_agent.modules.completion.completion_context import CompletionContext
from online_dfs_agent.modules.completion.completion_detector import CompletionResult, LLMCompletionDetector, COMPLETION_DETECTOR_PROMPT
from online_dfs_agent.modules.controller.dfs_controller import DFSDecision, OnlineDFSController
from online_dfs_agent.modules.execution.executor import ExecutionMode, ExecutionResult, Executor
from online_dfs_agent.modules.memory.episode_trace import EpisodeTrace
from online_dfs_agent.modules.memory.execution_memory import ExecutionMemory
from online_dfs_agent.modules.planning.planner import LLMPlanner, PLANNER_PROMPT
from online_dfs_agent.modules.planning.task_plan import PlanStep, TaskPlan
from online_dfs_agent.modules.state.gui_state import GUIState
from online_dfs_agent.modules.state.state_observer import (
    StateObserver,
    TransientObservationError,
)

@dataclass(frozen=True)
class PipelineRunResult:
    #task_id: int
    success: bool
    final_answer: str | None
    reason: str
    decisions: int
    final_state_id: str
    final_url: str | None
    
WEBARENA_ROOT = Path.home() / "projects/webarena"
TASK_ID = 121

source_config = (
    WEBARENA_ROOT
    / "config_files"
    / f"{TASK_ID}.json"
)

with source_config.open("r", encoding="utf-8") as file:
    task_config = json.load(file)

if "shopping_admin" not in task_config.get("sites", []):
    raise ValueError(
        f"Task {TASK_ID} is not a shopping_admin task"
    )

# The official config contains:
# "./.auth/shopping_admin_state.json"

# Convert it to an absolute path because pipeline_test.py is executed
# from your hgbp repository, not necessarily from the WebArena folder.
storage_state = task_config.get("storage_state")

if storage_state:
    task_config["storage_state"] = str(
        (WEBARENA_ROOT / storage_state).resolve()
    )

runtime_config = (
    REPO_ROOT
    / "experiments"
    / f"webarena_task_{TASK_ID}.json"
)

runtime_config.write_text(
    json.dumps(task_config, indent=2),
    encoding="utf-8",
)

TASK_CONFIG = str(runtime_config)
TASK_VARIABLES = {
   "product": "Strike Endurance Tee",
}


def render_task_instruction(task_config: dict[str, object], variables: dict[str, object]) -> str:
    # if task variables is empty, return task_config["intent"], otherwise add variables using task_config["intent_template"] replace {{variable_name}} with variable value
    if not variables:
        return task_config["intent"]
    for name, value in variables.items():
        rendered = task_config["intent_template"].replace(f"{{{{{name}}}}}", str(value))
    return rendered


TASK_INSTRUCTION = render_task_instruction(
    task_config,
    TASK_VARIABLES,
)

MAX_DFS_DECISIONS = 50

# TASK_CONFIG = str(REPO_ROOT / "experiments" / "shopping_admin_local.json")

# # TASK_INSTRUCTION = (
# #     "Log into the Magento Admin page using username admin and password admin1234. and return the current Revenue value from the dashboard."
# #     "The task is complete when the admin dashboard is visible and you read the Revenue value."
# # )

# TASK_INSTRUCTION = (
#     "Log into the Magento Admin page using username admin and password admin1234 and read the price value of the last order."
#    # "The task is complete when the admin dashboard is visible and you read the Revenue value."
# )

# MAX_DFS_DECISIONS = 20


def make_env() -> ScriptBrowserEnv:
    return ScriptBrowserEnv(
        headless=False,
        observation_type="accessibility_tree",
        current_viewport_only=False,
        viewport_size={"width": 1280, "height": 720},
        sleep_after_execution=1.0,
    )


def build_completion_context(
    task_instruction: str,
    state: GUIState,
    execution_memory: ExecutionMemory,
    last_completion_result: CompletionResult | None,
    plan: TaskPlan,
) -> CompletionContext:
    return CompletionContext(
        task_instruction=task_instruction,
        current_state=state,
        action_history=execution_memory.action_history(),
        last_completion_result=last_completion_result,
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



def main() -> PipelineRunResult:
    
    #print_run_config()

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
        print("TASK: ", TASK_INSTRUCTION)
        steps=[
                "Open the Reports menu in Magento Admin.",
                "Open Reviews by product.",
                "Find reviews of the product Strike Endurance Tee.",
                "Read the reviews of the product Strike Endurance Tee.",
                "Return the reason why customers like Strike Endurance Tee."
                ]
        plan_steps = tuple(PlanStep(index=i + 1, description=step) for i, step in enumerate(steps))
        plan = TaskPlan(task_instruction=TASK_INSTRUCTION, steps=plan_steps)
        # plan = planner.plan(
        #     task_instruction=TASK_INSTRUCTION,
        #     initial_observation=state.observation_text,
        #     initial_url=state.url,
        # )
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
                last_completion_result=controller.last_completion_result,
                plan=plan,
            )

            action_generation_context = build_action_generation_context(
                task_instruction=TASK_INSTRUCTION,
                state=state,
                execution_memory=execution_memory,
                controller=controller,
                plan=plan,
            )
            
            print("Current Observation:", state.observation_text)
            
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
                print(
                    "DFS Controller indicates the task is done. "
                    "Stopping execution."
                )

                return PipelineRunResult(
                    #task_id=TASK_ID,
                    success=decision.is_success,
                    final_answer=decision.final_answer,
                    reason=decision.reason,
                    decisions=step_index,
                    final_state_id=state.state_id,
                    final_url=state.url,
                )

            if execution_result.done:
                print(
                    "Execution result indicates the environment is done. "
                    "Stopping execution."
                )

                return PipelineRunResult(
                    task_id=TASK_ID,
                    success=False,
                    final_answer=None,
                    reason=(
                        "WebArena environment terminated or truncated "
                        "before controller completion"
                    ),
                    decisions=step_index,
                    final_state_id=state.state_id,
                    final_url=state.url,
                )

        return PipelineRunResult(
            #task_id=TASK_ID,
            success=False,
            final_answer=None,
            reason=(
                f"Maximum DFS decisions reached: "
                f"{MAX_DFS_DECISIONS}"
            ),
            decisions=MAX_DFS_DECISIONS,
            final_state_id=state.state_id,
            final_url=state.url,
        )
    finally:
        adapter.close()


if __name__ == "__main__":
    result = main()

    print("\n" + "=" * 100)
    print("FINAL PIPELINE RESULT")
    print("=" * 100)

    print(
        json.dumps(
            asdict(result),
            indent=2,
            ensure_ascii=False,
        )
    )
    

def print_run_config():
    print("\n" + "=" * 100)
    print("RUN CONFIGURATION")
    print("=" * 100)

    print(
        json.dumps(
            {
                "task_id": TASK_ID,
                "task_instruction": TASK_INSTRUCTION,
                "task_config_path": str(TASK_CONFIG),
                "max_dfs_decisions": MAX_DFS_DECISIONS,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    print("Planner Prompt:")
    print(PLANNER_PROMPT)
    print("Actions Generator Prompt:")
    print(ACTIONS_PROMPT)
    print("Completion Detector Prompt:")
    print(COMPLETION_DETECTOR_PROMPT)


