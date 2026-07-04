from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlanStep:
    index: int
    description: str
    status: str = "pending"


@dataclass(frozen=True)
class TaskPlan:
    task_instruction: str
    steps: tuple[PlanStep, ...]

    def as_text(self) -> str:
        return "\n".join(
            f"{step.index}. [{step.status}] {step.description}"
            for step in self.steps
        )

    def is_empty(self) -> bool:
        return len(self.steps) == 0