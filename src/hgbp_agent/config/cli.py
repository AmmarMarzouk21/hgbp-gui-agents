import argparse
from dataclasses import asdict, replace
from pathlib import Path

from hgbp_agent.config.run_config import WebArenaRunConfig

DEFAULT_PIPELINE_CONFIG = (
    Path(__file__).resolve().parent
    / "config"
    / "pipeline.json"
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