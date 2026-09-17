from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from browser_env import create_stop_action


@dataclass
class TraceStep:
    raw_action: str
    env_action: Any
    observation: Any
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class EpisodeTrace:
    """
    Stores the live trajectory that produced the current
    WebArena state.

    After backtracking, the trace is reset and rebuilt from
    the replayed path.
    """

    initial_observation: Any | None = None
    initial_info: dict[str, Any] = field(
        default_factory=dict
    )
    steps: list[TraceStep] = field(
        default_factory=list
    )

    def reset(self) -> None:
        self.initial_observation = None
        self.initial_info = {}
        self.steps.clear()

    def add_initial_state(
        self,
        observation: Any,
        info: dict[str, Any],
    ) -> None:
        self.initial_observation = observation
        self.initial_info = info

    def add_step(
        self,
        raw_action: str,
        env_action: Any,
        observation: Any,
        reward: float = 0.0,
        terminated: bool = False,
        truncated: bool = False,
        info: dict[str, Any] | None = None,
    ) -> None:
        self.steps.append(
            TraceStep(
                raw_action=raw_action,
                env_action=env_action,
                observation=observation,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info or {},
            )
        )

    def to_webarena_trajectory(
        self,
        final_answer: str | None,
    ) -> list[Any]:
        """
        Convert to WebArena's expected format:

            state0,
            action0,
            state1,
            action1,
            state2,
            ...
            stop_action
        """
        if self.initial_observation is None:
            raise RuntimeError(
                "Episode trace has no initial observation."
            )

        trajectory: list[Any] = [
            {
                "observation": (
                    self.initial_observation
                ),
                "info": self.initial_info,
            }
        ]

        for step in self.steps:
            if step.env_action is None:
                continue

            trajectory.append(
                step.env_action
            )

            trajectory.append(
                {
                    "observation": (
                        step.observation
                    ),
                    "info": step.info,
                }
            )

        trajectory.append(
            create_stop_action(
                final_answer or ""
            )
        )

        return trajectory

    def raw_actions(self) -> list[str]:
        return [
            step.raw_action
            for step in self.steps
        ]

    def observations(self) -> list[Any]:
        if self.initial_observation is None:
            return [
                step.observation
                for step in self.steps
            ]

        return [
            self.initial_observation,
            *[
                step.observation
                for step in self.steps
            ],
        ]

    def last_observation(
        self,
    ) -> Any | None:
        if self.steps:
            return self.steps[-1].observation

        return self.initial_observation

    def num_steps(self) -> int:
        return len(self.steps)

    def is_empty(self) -> bool:
        return (
            self.initial_observation is None
            and not self.steps
        )