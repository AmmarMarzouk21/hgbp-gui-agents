from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = REPOSITORY_ROOT / "src" / "hgbp_agent" / "config" / "pipeline.json"

DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / "results" / "suites"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a fixed suite of WebArena tasks sequentially."
    )

    parser.add_argument(
        "suite",
        type=Path,
        help="Path to a suite JSON file.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Pipeline configuration used for every task.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory where suite results are stored.",
    )

    return parser.parse_args()


def load_suite(
    path: Path,
) -> tuple[str, list[int]]:
    data = json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )

    name = data.get("name")
    task_ids = data.get("task_ids")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Suite must contain a non-empty 'name'.")

    if (
        not isinstance(task_ids, list)
        or not task_ids
        or not all(isinstance(task_id, int) for task_id in task_ids)
    ):
        raise ValueError(
            "Suite must contain a non-empty " "'task_ids' list of integers."
        )

    return name.strip(), task_ids


def read_result_summary(
    result_path: Path,
) -> tuple[bool | None, str | None]:
    if not result_path.exists():
        return None, None

    try:
        data = json.loads(
            result_path.read_text(
                encoding="utf-8",
            )
        )
    except Exception:
        return None, None

    result = data.get(
        "result",
        {},
    )

    return (
        result.get("success"),
        result.get("validator_status"),
    )


def run_task(
    *,
    task_id: int,
    suite_run_id: str,
    output_directory: Path,
    config_path: Path,
) -> dict[str, object]:
    run_id = f"{suite_run_id}_task_{task_id}"

    task_directory = output_directory / f"task_{task_id}"

    task_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_path = task_directory / f"{run_id}.json"

    log_path = task_directory / f"{run_id}.log"

    command = [
        sys.executable,
        str(REPOSITORY_ROOT / "src" / "hgbp_agent" / "main.py"),
        "--config",
        str(config_path),
        "--task-id",
        str(task_id),
        "--run-id",
        run_id,
        "--result-json",
        str(result_path),
    ]

    print()
    print("=" * 80)
    print(f"Running task {task_id}")
    print("=" * 80)

    with log_path.open(
        "w",
        encoding="utf-8",
    ) as log_file:
        process = subprocess.Popen(
            command,
            cwd=REPOSITORY_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        return_code = process.wait()

    success, validator_status = read_result_summary(result_path)

    print(
        f"Task {task_id} finished. "
        f"process_return_code={return_code}, "
        f"success={success}, "
        f"validator={validator_status}"
    )

    return {
        "task_id": task_id,
        "run_id": run_id,
        "process_return_code": return_code,
        "success": success,
        "validator_status": validator_status,
        "result_path": str(result_path),
        "log_path": str(log_path),
    }


def main() -> int:
    args = parse_args()

    suite_path = args.suite.expanduser().resolve()

    config_path = args.config.expanduser().resolve()

    output_root = args.output_root.expanduser().resolve()

    suite_name, task_ids = load_suite(suite_path)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    suite_run_id = f"{suite_name}_{timestamp}"

    output_directory = output_root / suite_run_id

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )
    

    with config_path.open("r", encoding="utf-8") as f:
        pipeline_config = json.load(f)

    reset_docker_each_task = pipeline_config.get(
        "reset_docker_container", False
    )

    if not reset_docker_each_task:
        subprocess.run(
            [
                "bash",
                str(REPOSITORY_ROOT / "scripts/reset_docker_container.sh"),
            ],
            check=True,
        )

    results: list[dict[str, object]] = []

    for task_id in task_ids:
        try:
            result = run_task(
                task_id=task_id,
                suite_run_id=suite_run_id,
                output_directory=(output_directory),
                config_path=config_path,
            )

        except Exception as exc:
            print(f"Task {task_id} crashed: " f"{exc}")

            result = {
                "task_id": task_id,
                "run_id": None,
                "process_return_code": None,
                "success": None,
                "validator_status": "runner_error",
                "error": str(exc),
            }

        results.append(result)
        
        
    total_tasks = len(results)

    successful_tasks = sum(
        result.get("success") is True
        for result in results
    )

    failed_tasks = sum(
        result.get("success") is False
        for result in results
    )

    unresolved_tasks = sum(
        result.get("success") is None
        for result in results
    )

    validator_passes = sum(
        result.get("validator_status") == "pass"
        for result in results
    )

    validator_failures = sum(
        result.get("validator_status") == "fail"
        for result in results
    )

    validator_errors = sum(
        result.get("validator_status") == "error"
        for result in results
    )

    validator_not_run = sum(
        result.get("validator_status") == "not_run"
        for result in results
    )

    process_errors = sum(
        result.get("process_return_code") not in {
            0,
            None,
        }
        for result in results
    )

    resolved_tasks = (
        successful_tasks
        + failed_tasks
    )

    success_rate = (
        successful_tasks / total_tasks
        if total_tasks
        else 0.0
    )

    resolved_success_rate = (
        successful_tasks / resolved_tasks
        if resolved_tasks
        else None
    )

    summary = {
        "suite_name": suite_name,
        "suite_run_id": suite_run_id,
        "task_ids": task_ids,

        "statistics": {
            "total_tasks": total_tasks,
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
            "unresolved_tasks": unresolved_tasks,
            "success_rate": success_rate,
            "resolved_success_rate": (
                resolved_success_rate
            ),
            "validator_passes": validator_passes,
            "validator_failures": validator_failures,
            "validator_errors": validator_errors,
            "validator_not_run": validator_not_run,
            "process_errors": process_errors,
        },

        "runs": results,
    }

    summary_path = output_directory / "suite_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("SUITE FINISHED")
    print("=" * 80)
    print(
        f"Tasks: {total_tasks}"
    )

    print(
        f"Successful: {successful_tasks}"
    )

    print(
        f"Failed: {failed_tasks}"
    )

    print(
        f"Unresolved: {unresolved_tasks}"
    )

    print(
        f"Success rate: "
        f"{success_rate * 100:.2f}%"
    )

    if resolved_success_rate is not None:
        print(
            f"Resolved-run success rate: "
            f"{resolved_success_rate * 100:.2f}%"
        )
    print(f"Summary saved to: " f"{summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
