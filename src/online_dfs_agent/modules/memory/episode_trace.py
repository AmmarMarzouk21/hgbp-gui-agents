from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceStep:
    raw_action: str
    env_action: Any
    observation: Any
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeTrace:
    """
    Stores the raw executed episode.
    """

    initial_observation: Any | None = None
    steps: list[TraceStep] = field(default_factory=list)

    def reset(self) -> None:
        self.initial_observation = None
        self.steps.clear()

    def add_initial_observation(self, observation: Any) -> None:
        self.initial_observation = observation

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

    def to_webarena_trajectory(self) -> list[Any]:
        """
        Converts to the trajectory format expected by WebArena evaluators:

            obs0, action0, obs1, action1, obs2, ...

        WebArena evaluators usually need env_action objects, not raw action strings.
        """
        if self.initial_observation is None:
            return []

        trajectory: list[Any] = [self.initial_observation]

        for step in self.steps:
            if step.env_action is None:
                continue

            trajectory.append(step.env_action)
            trajectory.append(step.observation)

        return trajectory

    def raw_actions(self) -> list[str]:
        return [step.raw_action for step in self.steps]

    def observations(self) -> list[Any]:
        if self.initial_observation is None:
            return [step.observation for step in self.steps]

        return [self.initial_observation] + [step.observation for step in self.steps]

    def last_observation(self) -> Any | None:
        if self.steps:
            return self.steps[-1].observation

        return self.initial_observation

    def num_steps(self) -> int:
        return len(self.steps)

    def is_empty(self) -> bool:
        return self.initial_observation is None and not self.steps