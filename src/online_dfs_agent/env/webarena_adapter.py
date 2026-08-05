from __future__ import annotations
import re
import time

from browser_env.utils import DetachedPage
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from browser_env import ScriptBrowserEnv, create_id_based_action
from evaluation_harness.evaluators import evaluator_router


@dataclass
class StepResult:
    observation: Any
    env_action: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class WebArenaAdapter:
    """
    An adapter around WebArena.

    Responsibilities:
    - reset task
    - expose current observation
    - execute exactly one action
    - parse raw ID-based WebArena action strings
    - call WebArena validator on an externally stored trajectory
    """

    def __init__(
        self,
        env: ScriptBrowserEnv,
    ):
        self.env = env

        self.action_parser = create_id_based_action
        self.evaluator_factory = evaluator_router

        self.task_config_path: str | None = None
        self.task_config: dict[str, Any] = {}

        self.last_observation: Any | None = None
        self.last_info: dict[str, Any] = {}

        self.last_reward: float = 0.0
        self.terminated: bool = False
        self.truncated: bool = False

    def reset(self, task_config_path: str) -> Any:
        """
        Reset WebArena task and return initial observation.
        """
        self.task_config_path = str(Path(task_config_path))

        with open(self.task_config_path, "r", encoding="utf-8") as file:
            self.task_config = json.load(file)

        self.last_observation = None
        self.last_info = {}
        self.last_reward = 0.0
        self.terminated = False
        self.truncated = False

        observation, info = self.env.reset(options={"config_file": self.task_config_path})

        self.last_observation = observation
        self.last_info = info

        return observation

    def observe(self) -> Any:
        """
        Return cached current observation.
        """
        return self.last_observation

    def execute_action(self, action: str) -> StepResult:
        """
        Execute exactly one WebArena action.

        Input:
            raw action string, e.g.:
                click [32]
                type [10] admin
                scroll [down]
                go_back

        Output:
            StepResult containing the new observation and env_action object.
        """

        if self.is_done():
            return StepResult(
                observation=self.last_observation,
                env_action=None,
                reward=self.last_reward,
                terminated=self.terminated,
                truncated=self.truncated,
                info=self.last_info,
            )

        env_action = self.parse_action(action)

        observation, reward, terminated, truncated, info = self.env.step(env_action)

        self.last_observation = observation
        self.last_reward = float(reward or 0.0)
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)
        self.last_info = info

        return StepResult(
            observation=observation,
            env_action=env_action,
            reward=self.last_reward,
            terminated=self.terminated,
            truncated=self.truncated,
            info=info,
        )

    def parse_action(self, action: str) -> Any:
        """
        Convert raw WebArena action string into WebArena's internal action object.
        """
        if not isinstance(action, str):
            return action

        if self.action_parser is None:
            raise RuntimeError(
                "Could not import create_id_based_action. "
                "Run inside the WebArena environment or inject action_parser manually."
            )

        return self.action_parser(action)

    def validate_success(self, trajectory: list[Any]) -> bool:
        """
        Call WebArena task validator on an externally stored trajectory.
        """

        evaluator = self.evaluator_factory(self.task_config_path)

        page = getattr(self.env, "page", None)
        client = self.env.get_page_client(page)

        score = evaluator(
                trajectory=trajectory,
                config_file=self.task_config_path,
                page=page,
                client=client,
            )

        return score == 1.0 #TODO check later

    def get_task_instruction(self) -> str:
        """
        Return the natural language task instruction from the WebArena config.
        """
        if not self.task_config:
            raise RuntimeError("Call reset(...) before get_task_instruction().")

        for key in ("intent", "instruction", "task_instruction", "objective"):
            value = self.task_config.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise KeyError(
            "Could not find task instruction in config. "
            "Expected one of: intent, instruction, task_instruction, objective."
        )

    def is_done(self) -> bool:
        return self.terminated or self.truncated
    
    def execute_generic_click(
        self,
        target_name: str,
    ) -> StepResult:
        """
        Click a named generic element directly through Playwright.

        WebArena ID-based clicks do not reliably activate accessibility
        nodes whose role is "generic".
        """
        if self.is_done():
            return StepResult(
                observation=self.last_observation,
                env_action=None,
                reward=self.last_reward,
                terminated=self.terminated,
                truncated=self.truncated,
                info=self.last_info,
            )

        label = target_name or ""

        # Remove literal escaped private-use icons.
        label = re.sub(
            r"\\u(?:e[0-9a-f]{3}|f[0-8][0-9a-f]{2})",
            " ",
            label,
            flags=re.IGNORECASE,
        )

        # Remove actual private-use icon characters.
        label = re.sub(
            r"[\ue000-\uf8ff]",
            " ",
            label,
        )

        label = re.sub(
            r"\s+",
            " ",
            label,
        ).strip()

        if not label:
            raise ValueError(
                "Generic click target has no usable text."
            )

        page = self.env.page
        success = False
        fail_error = ""

        try:
            matches = page.get_by_text(
                label,
                exact=True,
            )

            visible_matches = [
                matches.nth(index)
                for index in range(matches.count())
                if matches.nth(index).is_visible()
            ]

            if len(visible_matches) != 1:
                raise RuntimeError(
                    f"Expected one visible exact match for "
                    f"{label!r}, found {len(visible_matches)}."
                )

            target = visible_matches[0]

            target.scroll_into_view_if_needed()
            target.click()

            success = True

        except Exception as exc:
            fail_error = str(exc)

        if self.env.sleep_after_execution > 0:
            time.sleep(
                self.env.sleep_after_execution
            )

        # Obtain a fresh WebArena observation after the Playwright click.
        observation = self.env._get_obs()
        observation_metadata = (
            self.env._get_obs_metadata()
        )

        info = {
            "page": DetachedPage(
                page.url,
                page.content(),
            ),
            "fail_error": fail_error,
            "observation_metadata": (
                observation_metadata
            ),
        }

        self.last_observation = observation
        self.last_info = info
        self.last_reward = float(success)

        return StepResult(
            observation=observation,
            env_action={
                "action_type": "generic_text_click",
                "target": label,
            },
            reward=self.last_reward,
            terminated=self.terminated,
            truncated=self.truncated,
            info=info,
        )

    def close(self) -> None:
        self.env.close()
