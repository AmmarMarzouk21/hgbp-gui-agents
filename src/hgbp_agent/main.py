from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Mapping
import os
import subprocess
from datetime import datetime, timezone

# Support both:
#   python -m hgbp_agent.main
# and:
#   python src/hgbp_agent/main.py
if __package__ in {None, ""}:
    SRC_DIR = Path(__file__).resolve().parents[1]

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

from browser_env import ScriptBrowserEnv

from hgbp_agent.config.run_config import (
    LLMRunConfig,
    WebArenaRunConfig,
    load_run_config,
)

from hgbp_agent.modules.planning.task_plan import (
    PlanStep,
    TaskPlan,
)
from hgbp_agent.pipeline_runner import (
    PipelineRunConfig,
    PipelineRunResult,
    run_pipeline,
)

from hgbp_agent.llm.llm_client import (
    LLMClientProtocol,
    OllamaNativeLLMClient,
    OpenAICompatibleLLMClient,
)

from hgbp_agent.evaluation.results.result_writer import (
    pipeline_result_to_dict,
    write_pipeline_result,
    collect_git_metadata,
    collect_system_metadata,
)

from hgbp_agent.modules.actions.valid_actions import (
    ValidActions,
)

from hgbp_agent.modules.actions.actions_generator import LLMActionGenerator
from hgbp_agent.modules.completion.completion_detector import LLMCompletionDetector
from hgbp_agent.modules.planning.planner import LLMPlanner

from hgbp_agent.env.webarena_runtime import (
    load_webarena_task_config,
    render_task_instruction,
    write_runtime_task_config,
    make_env,
)

from hgbp_agent.config.cli import (
    apply_cli_overrides,
    parse_args,
)

from hgbp_agent.llm.client_factory import build_llm_client

DEFAULT_PIPELINE_CONFIG = (
    Path(__file__).resolve().parent
    / "config"
    / "pipeline.json"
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
    llm_client: LLMClientProtocol,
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
        prefix="hgbp_agent_",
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
        "variant": "baseline_online_dfs",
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