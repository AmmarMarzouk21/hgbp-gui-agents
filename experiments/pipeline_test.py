from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
CONFIG_PATH = (
    REPO_ROOT
    / "experiments"
    / "configs"
    / "webarena_task_121.json"
)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from online_dfs_agent.main import (
    load_run_config,
    print_pipeline_result,
    run_webarena_task,
)


def main() -> None:
    config = load_run_config(CONFIG_PATH)
    result = run_webarena_task(config)
    print_pipeline_result(result)


if __name__ == "__main__":
    main()