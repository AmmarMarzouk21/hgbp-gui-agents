from __future__ import annotations

import argparse
import json
from logging import config
import sys
import tempfile
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Mapping
import os
import subprocess
from datetime import datetime, timezone

# Support both:
#   python -m online_dfs_agent.main
# and:
#   python src/online_dfs_agent/main.py
if __package__ in {None, ""}:
    SRC_DIR = Path(__file__).resolve().parents[1]

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

from browser_env import ScriptBrowserEnv

from online_dfs_agent.config.run_config import (
    LLMRunConfig,
    WebArenaRunConfig,
    load_run_config,
)

from online_dfs_agent.modules.planning.task_plan import (
    PlanStep,
    TaskPlan,
)
from online_dfs_agent.pipeline_runner import (
    PipelineRunConfig,
    PipelineRunResult,
    run_pipeline,
)

from online_dfs_agent.llm.llm_client import (
    LLMClientProtocol,
    OllamaNativeLLMClient,
    OpenAICompatibleLLMClient,
)

from online_dfs_agent.evaluation.results.result_writer import (
    pipeline_result_to_dict,
    write_pipeline_result,
)

from online_dfs_agent.modules.actions.valid_actions import (
    ValidActions,
)

from online_dfs_agent.evaluation.results.result_writer import (
    collect_git_metadata,
    collect_system_metadata,
    pipeline_result_to_dict,
    write_pipeline_result,
)

from online_dfs_agent.modules.actions.actions_generator import LLMActionGenerator
from online_dfs_agent.modules.completion.completion_detector import LLMCompletionDetector
from online_dfs_agent.modules.planning.planner import LLMPlanner

DEFAULT_PIPELINE_CONFIG = (
    Path(__file__).resolve().parent
    / "config"
    / "pipeline.json"
)

DEFAULT_MODEL = "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL"


def build_llm_client(
    config: LLMRunConfig,
) -> LLMClientProtocol:
    
    model = (
        config.model
        or os.getenv("MODEL_NAME")
        or DEFAULT_MODEL
    )

    base_url = (
        config.base_url
        or os.getenv("LLM_BASE_URL")
        or "http://localhost:11434"
    )

    if config.num_ctx is not None:
        num_ctx = config.num_ctx
    else:
        num_ctx = int(
            os.getenv(
                "OLLAMA_NUM_CTX",
                "64000",
            )
        )

    api_key = (
        config.api_key
        or os.getenv("OPENAI_API_KEY")
        or "ollama"
    )
    if config.client == "ollama_native":
        return OllamaNativeLLMClient(
            model=model,
            base_url=base_url,
            num_ctx=num_ctx,
            timeout=config.timeout_seconds,
        )

    if config.client == "openai_compatible":
        return OpenAICompatibleLLMClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
        )

    raise ValueError(
        f"Unknown LLM client: {config.client}"
    )


def load_webarena_task_config(
    *,
    task_id: int,
    webarena_root: Path,
) -> dict[str, object]:
    source_config = (
        webarena_root
        / "config_files"
        / f"{task_id}.json"
    )

    if not source_config.exists():
        raise FileNotFoundError(
            f"WebArena task config not found: {source_config}"
        )

    with source_config.open(
        "r",
        encoding="utf-8",
    ) as file:
        task_config = json.load(file)

    if not isinstance(task_config, dict):
        raise ValueError(
            f"Task config must be a JSON object: {source_config}"
        )

    return task_config


def render_task_instruction(
    task_config: Mapping[str, object],
) -> str:
    # Some WebArena configs may already contain
    # the completely rendered instruction.
    intent = task_config.get("intent")

    if (
        isinstance(intent, str)
        and intent.strip()
    ):
        return intent.strip()

    template = task_config.get(
        "intent_template"
    )

    if not isinstance(template, str):
        raise KeyError(
            "Task config contains neither a valid "
            "'intent' nor 'intent_template'."
        )

    variables = task_config.get(
        "instantiation_dict",
        {},
    )

    if not isinstance(variables, dict):
        raise ValueError(
            "WebArena task 'instantiation_dict' "
            "must be a dictionary."
        )

    rendered = template

    for name, value in variables.items():
        rendered = rendered.replace(
            f"{{{{{name}}}}}",
            str(value),
        )

    if "{{" in rendered or "}}" in rendered:
        raise ValueError(
            "WebArena task instruction still contains "
            f"unresolved template variables: {rendered}"
        )

    return rendered


def write_runtime_task_config(
    *,
    task_config: Mapping[str, object],
    task_id: int,
    webarena_root: Path,
    runtime_directory: Path,
) -> Path:
    runtime_config = dict(task_config)

    storage_state = runtime_config.get("storage_state")

    if isinstance(storage_state, str) and storage_state:
        storage_path = Path(storage_state)

        if not storage_path.is_absolute():
            storage_path = (
                webarena_root / storage_path
            ).resolve()

        runtime_config["storage_state"] = str(
            storage_path
        )

    runtime_config_path = (
        runtime_directory
        / f"webarena_task_{task_id}.json"
    )

    runtime_config_path.write_text(
        json.dumps(
            runtime_config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return runtime_config_path


def make_env(
    config: WebArenaRunConfig,
) -> ScriptBrowserEnv:
    return ScriptBrowserEnv(
        headless=config.headless,
        observation_type=config.observation_type,
        current_viewport_only=config.current_viewport_only,
        viewport_size={
            "width": config.viewport_width,
            "height": config.viewport_height,
        },
        sleep_after_execution=config.sleep_after_execution_seconds,
    )


def build_task_plan(
    *,
    task_instruction: str,
    plan_steps: tuple[str, ...],
) -> TaskPlan:
    steps = tuple(
        PlanStep(
            index=index,
            description=description,
        )
        for index, description in enumerate(
            plan_steps,
            start=1,
        )
    )

    return TaskPlan(
        task_instruction=task_instruction,
        steps=steps,
    )


def run_webarena_task(
    *,
    task_id: int,
    config: WebArenaRunConfig,
) -> PipelineRunResult:
    task_config = load_webarena_task_config(
        task_id=task_id,
        webarena_root=config.webarena_root,
    )

    task_instruction = (
        render_task_instruction(
            task_config
        )
    )

    plan = None

    if not config.use_planner:
        if not config.plan_steps:
            raise ValueError(
                "use_planner is false, but no plan_steps "
                "were provided."
            )

        plan = build_task_plan(
            task_instruction=task_instruction,
            plan_steps=config.plan_steps,
        )

    with tempfile.TemporaryDirectory(
        prefix="online_dfs_agent_",
    ) as temporary_directory:
        runtime_config_path = (
            write_runtime_task_config(
                task_config=task_config,
                task_id=task_id,
                webarena_root=config.webarena_root,
                runtime_directory=Path(
                    temporary_directory
                ),
            )
        )

        env = make_env(config)
        
        llm_client = build_llm_client(
            config.llm
        )

        planner = LLMPlanner(
            llm_client=llm_client,
            **asdict(config.planner),
        )

        completion_detector = (
            LLMCompletionDetector(
                llm_client=llm_client,
                **asdict(
                    config.completion_detector
                ),
            )
        )

        valid_actions = ValidActions(
            **asdict(
                config.valid_actions
            )
        )

        action_generator = LLMActionGenerator(
            llm_client=llm_client,
            base_action_generator=valid_actions,
            **asdict(
                config.action_generator
            ),
        )

        return run_pipeline(
            env=env,
            config=PipelineRunConfig(
                task_id=task_id,
                task_config_path=str(
                    runtime_config_path
                ),
                task_instruction=task_instruction,
                max_dfs_decisions=(
                    config.max_dfs_decisions
                ),
                print_observations=(
                    config.print_observations
                ),
                state_hash_size=(
                    config.state_observer.hash_size
                ),

                strip_element_ids_from_state_id=(
                    config.state_observer
                    .strip_element_ids_from_state_id
                ),

                strip_focus_flags=(
                    config.state_observer
                    .strip_focus_flags
                ),

                reset_trace_on_backtrack=(
                    config.recovery
                    .reset_trace_on_backtrack
                ),

                stop_replay_if_env_done=(
                    config.recovery
                    .stop_replay_if_env_done
                ),

                state_difference_tolerance=(
                    config.recovery
                    .state_difference_tolerance
                ),
            ),
            plan=plan,
            planner=planner,
            completion_detector=completion_detector,
            action_generator=action_generator
        )


def print_pipeline_result(
    result: PipelineRunResult,
    *,
    run_id: str,
    config: WebArenaRunConfig,
    llm_client: LLMClientProtocol,
    started_at_utc: str,
    finished_at_utc: str,
    experiment_metadata: dict[str, object],
) -> None:
    print("\n" + "=" * 100)
    print("FINAL PIPELINE RESULT")
    print("=" * 100)

    print(
        json.dumps(
            pipeline_result_to_dict(
                result=result,
                run_id=run_id,
                config=config,
                llm_client=llm_client,
                started_at_utc=started_at_utc,
                finished_at_utc=finished_at_utc,
                experiment_metadata=experiment_metadata,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


def apply_cli_overrides(
    base: WebArenaRunConfig,
    args: argparse.Namespace,
) -> WebArenaRunConfig:
    llm = replace(
        base.llm,

        client=(
            args.llm_client
            if args.llm_client is not None
            else base.llm.client
        ),

        model=(
            args.llm_model
            if args.llm_model is not None
            else base.llm.model
        ),

        base_url=(
            args.llm_base_url
            if args.llm_base_url is not None
            else base.llm.base_url
        ),

        api_key=(
            args.llm_api_key
            if args.llm_api_key is not None
            else base.llm.api_key
        ),

        num_ctx=(
            args.llm_num_ctx
            if args.llm_num_ctx is not None
            else base.llm.num_ctx
        ),
    )

    if args.use_planner is not None:
        use_planner = (
            args.use_planner
        )

    elif args.plan_step is not None:
        use_planner = False

    else:
        use_planner = (
            base.use_planner
        )

    plan_steps = (
        tuple(args.plan_step)
        if args.plan_step is not None
        else base.plan_steps
    )

    config = replace(
        base,

        llm=llm,

        use_planner=use_planner,
        plan_steps=plan_steps,

        max_dfs_decisions=(
            args.max_decisions
            if args.max_decisions is not None
            else base.max_dfs_decisions
        ),

        webarena_root=(
            args.webarena_root.expanduser()
            if args.webarena_root is not None
            else base.webarena_root
        ),

        headless=(
            args.headless
            if args.headless is not None
            else base.headless
        ),

        current_viewport_only=(
            args.current_viewport_only
            if args.current_viewport_only
            is not None
            else base.current_viewport_only
        ),

        print_observations=(
            args.print_observations
            if args.print_observations
            is not None
            else base.print_observations
        ),

        reset_docker_container=(
            args.reset_docker_container
            if args.reset_docker_container
            is not None
            else base.reset_docker_container
        ),

        reset_ui_state=(
            args.reset_ui_state
            if args.reset_ui_state
            is not None
            else base.reset_ui_state
        ),
    )

    if (
        not config.use_planner
        and not config.plan_steps
    ):
        raise ValueError(
            "use_planner is false, but "
            "no plan_steps were provided."
        )

    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the online DFS agent on a WebArena task. "
            "CLI values override values loaded from --config."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_PIPELINE_CONFIG,
        help=(
            "Path to the pipeline configuration JSON. "
            f"Default: {DEFAULT_PIPELINE_CONFIG}"
        ),
    )
    parser.add_argument(
        "--task-id",
        type=int,
        required=True,
        help=(
            "WebArena task ID. The task configuration "
            "is loaded from "
            "<webarena_root>/config_files/<task_id>.json."
        ),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Unique identifier for this experiment run.",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        default=None,
        help="Optional path for the structured run result JSON.",
    )
    parser.add_argument(
        "--plan-step",
        action="append",
        default=None,
        help=(
            "Replace JSON plan_steps with CLI plan steps. "
            "May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--use-planner",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable the LLM planner. "
            "Use --use-planner or --no-use-planner."
        ),
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--webarena-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--current-viewport-only",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--print-observations",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--llm-client",
        type=str,
        choices=["ollama_native", "openai_compatible"],
        default=None,
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--llm-api-key",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--llm-num-ctx",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--reset-docker-container",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Reset the Docker container for the WebArena task. "
            "Use --reset-docker-container or "
            "--no-reset-docker-container."
        ),
    )
    parser.add_argument(
        "--reset-ui-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Reset the UI state for the WebArena task. "
            "Use --reset-ui-state or "
            "--no-reset-ui-state."
        ),
    )
    return parser.parse_args()

def pre_run_scripts(
    config: WebArenaRunConfig,
) -> None:
    scripts_directory = (
        Path(__file__).resolve().parents[2]
        / "scripts"
    )

    if config.reset_docker_container:
        print("Resetting Docker container...")

        subprocess.run(
            [
                "bash",
                str(
                    scripts_directory
                    / "reset_docker_container.sh"
                ),
            ],
            check=True,
        )

    if config.reset_ui_state:
        print("Resetting UI state...")

        subprocess.run(
            [
                "bash",
                str(
                    scripts_directory
                    / "reset_ui_state.sh"
                ),
            ],
            check=True,
        )


def main() -> PipelineRunResult:
    args = parse_args()

    base_config = load_run_config(
        args.config
    )
    
    config = apply_cli_overrides(
        base=base_config,
        args=args,
    )
    
    pre_run_scripts(config)
    
    llm_client = build_llm_client(
        config.llm
    )

    repository_root = (
        Path(__file__).resolve().parents[2]
    )

    experiment_metadata = {
        "code_git": collect_git_metadata(
            repository_root
        ),
        "webarena_git": collect_git_metadata(
            config.webarena_root
        ),
        "system": collect_system_metadata(),
    }

    started_at_utc = datetime.now(
        timezone.utc
    ).isoformat()
    
    result = run_webarena_task(
        task_id=args.task_id,
        config=config,
        llm_client=llm_client,
    )
    
    finished_at_utc = datetime.now(
        timezone.utc
    ).isoformat()

    print_pipeline_result(
        result=result,
        run_id=args.run_id,
        config=config,
        llm_client=llm_client,
        started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc,
        experiment_metadata=experiment_metadata,
    )
    
    if args.result_json is not None:
        write_pipeline_result(
            result=result,
            run_id=args.run_id,
            config=config,
            llm_client=llm_client,
            started_at_utc=started_at_utc,
            finished_at_utc=finished_at_utc,
            experiment_metadata=experiment_metadata,
            output_path=args.result_json,
        )

        print(
            "Structured result saved to:",
            args.result_json,
        )

    return result


if __name__ == "__main__":
    main()