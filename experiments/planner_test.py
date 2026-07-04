from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from online_dfs_agent.modules.planning.planner import LLMPlanner


def main() -> None:
    planner = LLMPlanner()

    plan = planner.plan(
        "Sign in to the Magento admin panel using the provided credentials."
    )

    print("TASK:")
    print(plan.task_instruction)
    print()

    print("PLAN:")
    print(plan.as_text())


if __name__ == "__main__":
    main()