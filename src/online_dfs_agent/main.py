from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
import os
import subprocess

# Support both:
#   python -m online_dfs_agent.main
# and:
#   python src/online_dfs_agent/main.py
if __package__ in {None, ""}:
    SRC_DIR = Path(__file__).resolve().parents[1]

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

from browser_env import ScriptBrowserEnv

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

from online_dfs_agent.modules.actions.actions_generator import LLMActionGenerator
from online_dfs_agent.modules.completion.completion_detector import LLMCompletionDetector
from online_dfs_agent.modules.planning.planner import LLMPlanner

DEFAULT_WEBARENA_ROOT = Path.home() / "projects" / "webarena"

DEFAULT_PIPELINE_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "config"
    / "pipeline.json"
)

DEFAULT_MODEL = "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL"


@dataclass(frozen=True)
class LLMRunConfig:
    client: str = "ollama_native"

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    num_ctx: int | None = None

@dataclass(frozen=True)
class WebArenaRunConfig:
    llm: LLMRunConfig = field(
        default_factory=LLMRunConfig
    )
    use_planner: bool = True
    plan_steps: tuple[str, ...] | None = None
    max_dfs_decisions: int = 50
    webarena_root: Path = DEFAULT_WEBARENA_ROOT
    headless: bool = False
    current_viewport_only: bool = False
    print_observations: bool = True
    reset_docker_container: bool = False
    reset_ui_state: bool = False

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
        )

    if config.client == "openai_compatible":
        return OpenAICompatibleLLMClient(
            model=model,
            base_url=(
                base_url.rstrip("/")
                + "/v1"
            ),
            api_key=api_key,
        )

    raise ValueError(
        f"Unknown LLM client: {config.client}"
    )

def load_run_config(
    config_path: str | Path,
) -> WebArenaRunConfig:
    """
    Load one agent-run configuration from JSON.
    """
    path = Path(config_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Run config not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Run config must be a JSON object: {path}"
        )

    return run_config_from_mapping(data)

def llm_config_from_mapping(
    data: Mapping[str, object],
) -> LLMRunConfig:
    raw_llm = data.get("llm", {})

    if not isinstance(raw_llm, dict):
        raise ValueError(
            "Run config field 'llm' must be an object."
        )

    client = raw_llm.get(
        "client",
        "ollama_native",
    )

    if client not in {
        "ollama_native",
        "openai_compatible",
    }:
        raise ValueError(
            "llm.client must be "
            "'ollama_native' or "
            "'openai_compatible'."
        )

    model = raw_llm.get("model")
    base_url = raw_llm.get("base_url")
    api_key = raw_llm.get("api_key")
    num_ctx = raw_llm.get("num_ctx")

    for name, value in {
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
    }.items():
        if (
            value is not None
            and not isinstance(value, str)
        ):
            raise ValueError(
                f"llm.{name} must be a string or null."
            )

    if (
        num_ctx is not None
        and (
            not isinstance(num_ctx, int)
            or num_ctx <= 0
        )
    ):
        raise ValueError(
            "llm.num_ctx must be a positive "
            "integer or null."
        )

    return LLMRunConfig(
        client=client,
        model=model,
        base_url=base_url,
        api_key=api_key,
        num_ctx=num_ctx,
    )

def run_config_from_mapping(
    data: Mapping[str, object],
) -> WebArenaRunConfig:
    
    use_planner = _read_bool(
        data,
        "use_planner",
        default=True,
    )

    raw_plan_steps = data.get("plan_steps")

    plan_steps: tuple[str, ...] | None

    if raw_plan_steps is None:
        plan_steps = None

    elif (
        isinstance(raw_plan_steps, list)
        and all(
            isinstance(step, str)
            for step in raw_plan_steps
        )
    ):
        plan_steps = tuple(
            step.strip()
            for step in raw_plan_steps
            if step.strip()
        )

    else:
        raise ValueError(
            "Run config field 'plan_steps' must be null "
            "or a list of strings."
        )

    if not use_planner and not plan_steps:
        raise ValueError(
            "Run config has use_planner=false, but "
            "no plan_steps were provided."
        )

    max_dfs_decisions = data.get(
        "max_dfs_decisions",
        50,
    )

    if (
        not isinstance(max_dfs_decisions, int)
        or max_dfs_decisions <= 0
    ):
        raise ValueError(
            "Run config field 'max_dfs_decisions' "
            "must be a positive integer."
        )

    raw_webarena_root = data.get(
        "webarena_root",
        str(DEFAULT_WEBARENA_ROOT),
    )

    if not isinstance(raw_webarena_root, str):
        raise ValueError(
            "Run config field 'webarena_root' "
            "must be a string."
        )
        
    llm = llm_config_from_mapping(data)

    return WebArenaRunConfig(
        llm=llm,
        use_planner=use_planner,
        plan_steps=plan_steps,
        max_dfs_decisions=max_dfs_decisions,
        webarena_root=Path(
            raw_webarena_root
        ).expanduser(),
        headless=_read_bool(
            data,
            "headless",
            default=False,
        ),
        current_viewport_only=_read_bool(
            data,
            "current_viewport_only",
            default=False,
        ),
        print_observations=_read_bool(
            data,
            "print_observations",
            default=True,
        ),
        reset_docker_container=_read_bool(
            data,
            "reset_docker_container",
            default=False,
        ),
        reset_ui_state=_read_bool(
            data,
            "reset_ui_state",
            default=False,
        ),
    )


def _read_bool(
    data: Mapping[str, object],
    name: str,
    *,
    default: bool,
) -> bool:
    value = data.get(name, default)

    if not isinstance(value, bool):
        raise ValueError(
            f"Run config field {name!r} must be boolean."
        )

    return value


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
    *,
    headless: bool,
    current_viewport_only: bool,
) -> ScriptBrowserEnv:
    return ScriptBrowserEnv(
        headless=headless,
        observation_type="accessibility_tree",
        current_viewport_only=current_viewport_only,
        viewport_size={
            "width": 1280,
            "height": 720,
        },
        sleep_after_execution=10.0,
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

        env = make_env(
            headless=config.headless,
            current_viewport_only=(
                config.current_viewport_only
            ),
        )
        
        llm_client = build_llm_client(
            config.llm
        )

        planner = LLMPlanner(
            llm_client=llm_client
        )

        completion_detector = LLMCompletionDetector(
            llm_client=llm_client
        )

        action_generator = LLMActionGenerator(
            llm_client=llm_client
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
) -> None:
    print("\n" + "=" * 100)
    print("FINAL PIPELINE RESULT")
    print("=" * 100)
    print(
        json.dumps(
            pipeline_result_to_dict(
                result,
                run_id=run_id,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


def apply_cli_overrides(
    base: WebArenaRunConfig | None,
    args: argparse.Namespace,
) -> WebArenaRunConfig:
    reset_docker_container = (
        base.reset_docker_container
        if base is not None
        else False
    )
    reset_ui_state = (
        base.reset_ui_state
        if base is not None
        else False
    )

    if args.reset_docker_container is not None:
        reset_docker_container = args.reset_docker_container

    if args.reset_ui_state is not None:
        reset_ui_state = args.reset_ui_state

    plan_steps = (
        tuple(args.plan_step)
        if args.plan_step is not None
        else (
            base.plan_steps
            if base is not None
            else None
        )
    )

    if args.use_planner is not None:
        use_planner = args.use_planner
    elif args.plan_step is not None:
        use_planner = False
    elif base is not None:
        use_planner = base.use_planner
    else:
        use_planner = True

    llm = LLMRunConfig(
        client=(
            args.llm_client
            if args.llm_client is not None
            else (
                base.llm.client
                if base is not None
                else "ollama_native"
            )
        ),
        model=(
            args.llm_model
            if args.llm_model is not None
            else (
                base.llm.model
                if base is not None
                else None
            )
        ),
        base_url=(
            args.llm_base_url
            if args.llm_base_url is not None
            else (
                base.llm.base_url
                if base is not None
                else None
            )
        ),
        api_key=(
            args.llm_api_key
            if args.llm_api_key is not None
            else (
                base.llm.api_key
                if base is not None
                else None
            )
        ),
        num_ctx=(
            args.llm_num_ctx
            if args.llm_num_ctx is not None
            else (
                base.llm.num_ctx
                if base is not None
                else None
            )
        ),
    )

    config = WebArenaRunConfig(
        llm=llm,
        use_planner=use_planner,
        plan_steps=plan_steps,
        max_dfs_decisions=(
            args.max_decisions
            if args.max_decisions is not None
            else (
                base.max_dfs_decisions
                if base is not None
                else 50
            )
        ),
        webarena_root=(
            args.webarena_root.expanduser()
            if args.webarena_root is not None
            else (
                base.webarena_root
                if base is not None
                else DEFAULT_WEBARENA_ROOT
            )
        ),
        headless=(
            args.headless
            if args.headless is not None
            else (
                base.headless
                if base is not None
                else False
            )
        ),
        current_viewport_only=(
            args.current_viewport_only
            if args.current_viewport_only is not None
            else (
                base.current_viewport_only
                if base is not None
                else False
            )
        ),
        print_observations=(
            args.print_observations
            if args.print_observations is not None
            else (
                base.print_observations
                if base is not None
                else True
            )
        ),
        reset_docker_container=reset_docker_container,
        reset_ui_state=reset_ui_state,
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
    
    result = run_webarena_task(
        task_id=args.task_id,
        config=config,
    )

    print_pipeline_result(result, run_id=args.run_id)
    
    if args.result_json is not None:
        write_pipeline_result(
            result=result,
            run_id=args.run_id,
            output_path=args.result_json,
        )

        print(
            "Structured result saved to:",
            args.result_json,
        )

    return result


if __name__ == "__main__":
    main()