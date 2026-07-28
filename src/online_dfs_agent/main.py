from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping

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


DEFAULT_WEBARENA_ROOT = Path.home() / "projects" / "webarena"


@dataclass(frozen=True)
class WebArenaRunConfig:
    task_id: int
    task_variables: Mapping[str, object] = field(
        default_factory=dict
    )
    use_planner: bool = True
    plan_steps: tuple[str, ...] | None = None
    max_dfs_decisions: int = 50
    webarena_root: Path = DEFAULT_WEBARENA_ROOT
    headless: bool = False
    current_viewport_only: bool = False
    print_observations: bool = True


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


def run_config_from_mapping(
    data: Mapping[str, object],
) -> WebArenaRunConfig:
    task_id = data.get("task_id")

    if not isinstance(task_id, int):
        raise ValueError(
            "Run config field 'task_id' must be an integer."
        )

    raw_variables = data.get("task_variables", {})

    if not isinstance(raw_variables, dict):
        raise ValueError(
            "Run config field 'task_variables' must be "
            "a JSON object."
        )

    use_planner = _read_bool(
        data,
        "use_planner",
        default=True,
    )

    raw_plan_steps = data.get("plan_steps")

    plan_steps: tuple[str, ...] | None

    if raw_plan_steps is None:
        plan_steps = None
    elif isinstance(raw_plan_steps, list) and all(
        isinstance(step, str)
        for step in raw_plan_steps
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

    headless = _read_bool(
        data,
        "headless",
        default=False,
    )
    current_viewport_only = _read_bool(
        data,
        "current_viewport_only",
        default=False,
    )
    print_observations = _read_bool(
        data,
        "print_observations",
        default=True,
    )

    return WebArenaRunConfig(
        task_id=task_id,
        task_variables=dict(raw_variables),
        use_planner=use_planner,
        plan_steps=plan_steps,
        max_dfs_decisions=max_dfs_decisions,
        webarena_root=Path(
            raw_webarena_root
        ).expanduser(),
        headless=headless,
        current_viewport_only=current_viewport_only,
        print_observations=print_observations,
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
    variables: Mapping[str, object],
) -> str:
    if variables:
        template = task_config.get("intent_template")

        if not isinstance(template, str):
            raise KeyError(
                "Task variables were supplied, but the task "
                "config has no string 'intent_template'."
            )

        rendered = template

        for name, value in variables.items():
            rendered = rendered.replace(
                f"{{{{{name}}}}}",
                str(value),
            )

        return rendered

    instruction = task_config.get("intent")

    if isinstance(instruction, str):
        return instruction

    template = task_config.get("intent_template")

    if isinstance(template, str):
        return template

    raise KeyError(
        "Task config contains neither a string 'intent' "
        "nor a string 'intent_template'."
    )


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
    config: WebArenaRunConfig,
) -> PipelineRunResult:
    task_config = load_webarena_task_config(
        task_id=config.task_id,
        webarena_root=config.webarena_root,
    )

    task_instruction = render_task_instruction(
        task_config=task_config,
        variables=config.task_variables,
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
                task_id=config.task_id,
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

        return run_pipeline(
            env=env,
            config=PipelineRunConfig(
                task_id=config.task_id,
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
        )


def print_pipeline_result(
    result: PipelineRunResult,
) -> None:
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


def parse_task_variables(
    raw_variables: list[str] | None,
) -> dict[str, str]:
    variables: dict[str, str] = {}

    for raw_variable in raw_variables or []:
        name, separator, value = raw_variable.partition("=")
        name = name.strip()

        if not separator or not name:
            raise ValueError(
                "Task variables must use NAME=VALUE format. "
                f"Received: {raw_variable!r}"
            )

        variables[name] = value

    return variables


def apply_cli_overrides(
    base: WebArenaRunConfig | None,
    args: argparse.Namespace,
) -> WebArenaRunConfig:
    if base is None and args.task_id is None:
        raise ValueError(
            "Provide --config or --task-id."
        )

    task_variables = (
        dict(base.task_variables)
        if base is not None
        else {}
    )
    task_variables.update(
        parse_task_variables(args.var)
    )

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
        # Supplying CLI plan steps means the caller intends
        # to use those steps unless --use-planner is explicit.
        use_planner = False
    elif base is not None:
        use_planner = base.use_planner
    else:
        use_planner = True

    config = WebArenaRunConfig(
        task_id=(
            args.task_id
            if args.task_id is not None
            else base.task_id
        ),
        task_variables=task_variables,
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
    )

    if not config.use_planner and not config.plan_steps:
        raise ValueError(
            "use_planner is false, but no plan_steps "
            "were provided."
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
        help="Path to a JSON run configuration.",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--var",
        action="append",
        default=None,
        metavar="NAME=VALUE",
        help=(
            "Add or override one task-template variable. "
            "May be supplied more than once."
        ),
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
    return parser.parse_args()


def main() -> PipelineRunResult:
    args = parse_args()

    base_config = (
        load_run_config(args.config)
        if args.config is not None
        else None
    )

    config = apply_cli_overrides(
        base=base_config,
        args=args,
    )

    result = run_webarena_task(config)
    print_pipeline_result(result)
    return result


if __name__ == "__main__":
    main()