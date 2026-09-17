from __future__ import annotations

from dataclasses import asdict
import json
import platform
from pathlib import Path
import subprocess
import sys

from hgbp_agent.config.run_config import (
    WebArenaRunConfig,
)
from hgbp_agent.llm.llm_client import (
    LLMClientProtocol,
)
from hgbp_agent.pipeline_runner import (
    PipelineRunResult,
)


def collect_git_metadata(
    repository: Path,
) -> dict[str, object]:
    def run_git(
        *args: str,
    ) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            )

            return result.stdout.strip()

        except Exception:
            return None

    branch = run_git(
        "rev-parse",
        "--abbrev-ref",
        "HEAD",
    )
    commit = run_git(
        "rev-parse",
        "HEAD",
    )
    status = run_git(
        "status",
        "--porcelain",
    )

    return {
        "branch": branch,
        "commit": commit,
        "dirty": (
            bool(status)
            if status is not None
            else None
        ),
    }


def collect_system_metadata() -> dict[str, object]:
    gpu_names: list[str] = []

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        gpu_names = [
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip()
        ]

    except Exception:
        pass

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu_names": gpu_names,
    }


def agent_config_to_dict(
    *,
    config: WebArenaRunConfig,
    llm_client: LLMClientProtocol,
) -> dict[str, object]:
    data = asdict(config)

    data["webarena_root"] = str(
        config.webarena_root
    )

    # Replace the requested LLM config with the
    # actual resolved client config.
    # This also guarantees API keys are never saved.
    data["llm"] = (
        llm_client.public_config()
    )

    data["search_algorithm"] = (
        "online_dfs"
    )
    data["backtracking_mode"] = (
        "reset_and_replay"
    )

    return data


def pipeline_result_to_dict(
    result: PipelineRunResult,
    *,
    run_id: str,
    config: WebArenaRunConfig,
    llm_client: LLMClientProtocol,
    started_at_utc: str,
    finished_at_utc: str,
    experiment_metadata: dict[str, object],
) -> dict[str, object]:
    result_data = asdict(result)

    task_id = result_data.pop(
        "task_id"
    )
    task_instruction = result_data.pop(
        "task_instruction"
    )
    metrics = result_data.pop(
        "metrics"
    )

    metrics[
        "total_environment_actions"
    ] = (
        result.metrics.total_environment_actions
    )

    metrics[
        "average_backtrack_depth"
    ] = (
        result.metrics.average_backtrack_depth
    )

    metrics[
        "recovery_success_rate"
    ] = (
        result.metrics.recovery_success_rate
    )

    return {
        "schema_version": 1,
        "run_id": run_id,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,

        "experiment": experiment_metadata,

        "task": {
            "benchmark": "webarena",
            "task_id": task_id,
            "task_instruction": task_instruction,
        },

        "agent_config": agent_config_to_dict(
            config=config,
            llm_client=llm_client,
        ),

        "result": result_data,

        "metrics": metrics,

        "llm_metrics": (
            llm_client.telemetry.summary()
        ),

        "llm_calls": (
            llm_client.telemetry.to_dicts()
        ),
    }


def write_pipeline_result(
    *,
    result: PipelineRunResult,
    run_id: str,
    config: WebArenaRunConfig,
    llm_client: LLMClientProtocol,
    started_at_utc: str,
    finished_at_utc: str,
    experiment_metadata: dict[str, object],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = pipeline_result_to_dict(
        result,
        run_id=run_id,
        config=config,
        llm_client=llm_client,
        started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc,
        experiment_metadata=experiment_metadata,
    )

    output_path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )