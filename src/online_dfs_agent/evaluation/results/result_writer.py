from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from online_dfs_agent.pipeline_runner import PipelineRunResult


def pipeline_result_to_dict(
    result: PipelineRunResult,
    run_id: str,
) -> dict[str, object]:
    data = asdict(result)

    data["metrics"]["total_environment_actions"] = (
        result.metrics.total_environment_actions
    )
    data["run_id"] = run_id

    return data


def write_pipeline_result(
    *,
    result: PipelineRunResult,
    run_id: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            pipeline_result_to_dict(
                result,
                run_id=run_id,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )