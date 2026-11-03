from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

DEFAULT_WEBARENA_ROOT = Path.home() / "projects" / "webarena"


@dataclass(frozen=True)
class LLMRunConfig:
    client: str = "ollama_native"

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None

    num_ctx: int | None = None
    timeout_seconds: int = 300
    seed: int = 42


@dataclass(frozen=True)
class PlannerRunConfig:
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 8192
    reasoning_effort: str = "medium"

    max_steps: int = 4
    max_context_elements: int = 60
    max_step_chars: int = 240


@dataclass(frozen=True)
class TrackerRunConfig:
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 3000
    reasoning_effort: str = "low"

    update_interval_actions: int = 5

    max_observation_chars_per_transition: int = 12000
    max_current_observation_chars: int = 25000
    max_failed_paths: int = 10
    max_lessons: int = 3


@dataclass(frozen=True)
class CompletionDetectorRunConfig:
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 12500
    reasoning_effort: str = "medium"

    max_current_observation_chars: int = 35000
    max_previous_observation_chars: int = 12000
    max_history_actions: int = 10


@dataclass(frozen=True)
class ActionGeneratorRunConfig:
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 25000
    reasoning_effort: str = "medium"

    max_current_observation_chars: int = 35000
    max_history_observation_chars: int = 15000
    max_history_actions: int = 20
    max_history_observations: int = 2
    max_failed_paths: int = 10

    max_candidate_actions: int = 220
    max_selected_actions: int = 12
    

@dataclass(frozen=True)
class HeuristicRunConfig:
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 6000
    reasoning_effort: str = "medium"

    num_samples: int = 1

    max_current_observation_chars: int = 35000
    max_history_observation_chars: int = 15000
    max_history_actions: int = 20
    max_history_observations: int = 2
    max_failed_paths: int = 10


@dataclass(frozen=True)
class ValidActionsRunConfig:
    dummy_text: str = "dummy"
    dummy_stop_answer: str = "done"

    max_rows_per_table: int = 20

    include_click: bool = True
    include_hover: bool = False
    include_type: bool = True

    include_scroll: bool = False
    include_press: bool = False

    include_new_tab: bool = False
    include_close_tab: bool = False
    include_tab_focus: bool = True

    include_go_back: bool = False
    include_go_forward: bool = False
    include_goto_current_url: bool = False

    include_stop: bool = False

    skip_filled_text_inputs: bool = False

    randomize_action_order: bool = False
    action_order_seed: int = 1

    scroll_directions: tuple[str, ...] = (
        "down",
        "up",
    )

    type_enter_flags: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class StateObserverRunConfig:
    hash_size: int = 16

    strip_element_ids_from_state_id: bool = True
    strip_focus_flags: bool = True


@dataclass(frozen=True)
class RecoveryRunConfig:
    reset_trace_on_backtrack: bool = True

    clear_bookmarks_on_initial_reset: bool = True
    clear_bookmarks_on_backtrack_reset: bool = True

    allow_state_mismatch: bool = True
    state_difference_tolerance: float = 0.05


@dataclass(frozen=True)
class FrontierReconsiderationRunConfig:
    enabled: bool = False
    failed_returns_threshold: int = 2
    review_on_exhaustion: bool = True
    max_reviews_per_state: int = 1
    max_new_actions: int = 2


@dataclass(frozen=True)
class FeatureRunConfig:
    use_tracker: bool = True
    use_heuristics: bool = True
    frontier_reconsideration: FrontierReconsiderationRunConfig = field(
        default_factory=FrontierReconsiderationRunConfig
    )


@dataclass(frozen=True)
class WebArenaRunConfig:
    features: FeatureRunConfig = field(default_factory=FeatureRunConfig)
    llm: LLMRunConfig = field(default_factory=LLMRunConfig)

    planner: PlannerRunConfig = field(default_factory=PlannerRunConfig)

    completion_detector: CompletionDetectorRunConfig = field(
        default_factory=CompletionDetectorRunConfig
    )
    
    tracker: TrackerRunConfig = field(
        default_factory=TrackerRunConfig
    )

    action_generator: ActionGeneratorRunConfig = field(
        default_factory=ActionGeneratorRunConfig
    )
    
    heuristic: HeuristicRunConfig = field(
        default_factory=HeuristicRunConfig
    )

    valid_actions: ValidActionsRunConfig = field(default_factory=ValidActionsRunConfig)

    state_observer: StateObserverRunConfig = field(
        default_factory=StateObserverRunConfig
    )

    recovery: RecoveryRunConfig = field(default_factory=RecoveryRunConfig)

    use_planner: bool = True
    plan_steps: tuple[str, ...] | None = None

    max_dfs_decisions: int = 50

    webarena_root: Path = DEFAULT_WEBARENA_ROOT

    headless: bool = False
    current_viewport_only: bool = False
    print_observations: bool = True

    observation_type: str = "accessibility_tree"

    viewport_width: int = 1280
    viewport_height: int = 720

    sleep_after_execution_seconds: float = 10.0

    reset_docker_container: bool = False


T = TypeVar("T")


def load_run_config(
    config_path: str | Path,
) -> WebArenaRunConfig:
    path = Path(config_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Run config not found: {path}")

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise TypeError("Run config must be a JSON object: " f"{path}")

    return run_config_from_mapping(data)


def run_config_from_mapping(
    data: Mapping[str, object],
) -> WebArenaRunConfig:
    allowed_fields = {
        "features",
        "llm",
        "planner",
        "completion_detector",
        "tracker",
        "action_generator",
        "heuristic",
        "valid_actions",
        "state_observer",
        "recovery",
        "use_planner",
        "plan_steps",
        "max_dfs_decisions",
        "webarena_root",
        "headless",
        "current_viewport_only",
        "print_observations",
        "observation_type",
        "viewport_width",
        "viewport_height",
        "sleep_after_execution_seconds",
        "reset_docker_container",
    }

    unknown_fields = set(data) - allowed_fields

    if unknown_fields:
        raise ValueError(
            "Unknown run config field(s): " + ", ".join(sorted(unknown_fields))
        )

    raw_features = data.get("features", {})
    if not isinstance(raw_features, dict):
        raise TypeError("'features' must be an object.")
    extra = set(raw_features) - {
        "use_tracker", "use_heuristics", "frontier_reconsideration"
    }
    if extra:
        raise ValueError(f"Unknown feature(s): {sorted(extra)}")

    review = _build_section(
        data=raw_features,
        name="frontier_reconsideration",
        config_type=FrontierReconsiderationRunConfig,
    )
    for name in ("enabled", "review_on_exhaustion"):
        if not isinstance(getattr(review, name), bool):
            raise TypeError(f"frontier_reconsideration.{name} must be boolean")
    for name, minimum in (
        ("failed_returns_threshold", 1),
        ("max_reviews_per_state", 0),
        ("max_new_actions", 0),
    ):
        value = getattr(review, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"frontier_reconsideration.{name} must be >= {minimum}")
    features = FeatureRunConfig(
        use_tracker=_read_bool(raw_features, "use_tracker", default=True),
        use_heuristics=_read_bool(raw_features, "use_heuristics", default=True),
        frontier_reconsideration=review,
    )

    llm = _build_section(
        data=data,
        name="llm",
        config_type=LLMRunConfig,
    )

    planner = _build_section(
        data=data,
        name="planner",
        config_type=PlannerRunConfig,
    )
    
    tracker = _build_section(
        data=data,
        name="tracker",
        config_type=TrackerRunConfig,
    )

    completion_detector = _build_section(
        data=data,
        name="completion_detector",
        config_type=(CompletionDetectorRunConfig),
    )

    action_generator = _build_section(
        data=data,
        name="action_generator",
        config_type=(ActionGeneratorRunConfig),
    )
    
    heuristic = _build_section(
        data=data,
        name="heuristic",
        config_type=HeuristicRunConfig,
    )

    valid_actions = _build_valid_actions_config(data)

    state_observer = _build_section(
        data=data,
        name="state_observer",
        config_type=StateObserverRunConfig,
    )

    recovery = _build_section(
        data=data,
        name="recovery",
        config_type=RecoveryRunConfig,
    )

    if (
        isinstance(recovery.state_difference_tolerance, bool)
        or not isinstance(recovery.state_difference_tolerance, (int, float))
        or not 0 <= recovery.state_difference_tolerance <= 1
    ):
        raise ValueError("state_difference_tolerance must be between 0 and 1")

    plan_steps = _read_plan_steps(data.get("plan_steps"))

    use_planner = _read_bool(
        data,
        "use_planner",
        default=True,
    )

    if not use_planner and not plan_steps:
        raise ValueError("use_planner=false requires " "at least one plan step.")

    max_dfs_decisions = _read_positive_int(
        data,
        "max_dfs_decisions",
        default=50,
    )

    raw_webarena_root = data.get(
        "webarena_root",
        str(DEFAULT_WEBARENA_ROOT),
    )

    if not isinstance(
        raw_webarena_root,
        str,
    ):
        raise TypeError("webarena_root must be a string.")

    observation_type = data.get(
        "observation_type",
        "accessibility_tree",
    )

    if not isinstance(
        observation_type,
        str,
    ):
        raise TypeError("observation_type must be a string.")

    viewport_width = _read_positive_int(
        data,
        "viewport_width",
        default=1280,
    )

    viewport_height = _read_positive_int(
        data,
        "viewport_height",
        default=720,
    )

    sleep_after_execution_seconds = _read_non_negative_float(
        data,
        "sleep_after_execution_seconds",
        default=10.0,
    )

    _validate_llm_config(llm)

    return WebArenaRunConfig(
        features=features,
        llm=llm,
        planner=planner,
        tracker=tracker,
        completion_detector=completion_detector,
        action_generator=action_generator,
        heuristic=heuristic,
        valid_actions=valid_actions,
        state_observer=state_observer,
        recovery=recovery,
        use_planner=use_planner,
        plan_steps=plan_steps,
        max_dfs_decisions=(max_dfs_decisions),
        webarena_root=Path(raw_webarena_root).expanduser(),
        headless=_read_bool(
            data,
            "headless",
            default=False,
        ),
        current_viewport_only=_read_bool(
            data,
            "current_viewport_only",
            default=False,
        ),
        print_observations=_read_bool(
            data,
            "print_observations",
            default=True,
        ),
        observation_type=(observation_type),
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        sleep_after_execution_seconds=(sleep_after_execution_seconds),
        reset_docker_container=_read_bool(
            data,
            "reset_docker_container",
            default=False,
        ),
    )


def _build_section(
    *,
    data: Mapping[str, object],
    name: str,
    config_type: type[T],
) -> T:
    raw = data.get(
        name,
        {},
    )

    if not isinstance(raw, dict):
        raise TypeError(f"{name!r} must be an object.")

    try:
        return config_type(**raw)

    except TypeError as exc:
        raise ValueError(f"Invalid {name!r} " f"configuration: {exc}") from exc


def _build_valid_actions_config(
    data: Mapping[str, object],
) -> ValidActionsRunConfig:
    raw = data.get(
        "valid_actions",
        {},
    )

    if not isinstance(raw, dict):
        raise TypeError("'valid_actions' must be " "an object.")

    values = dict(raw)

    if "scroll_directions" in values:
        raw_directions = values["scroll_directions"]

        if not isinstance(
            raw_directions,
            list,
        ):
            raise ValueError("valid_actions.scroll_directions " "must be a list.")

        values["scroll_directions"] = tuple(raw_directions)

    if "type_enter_flags" in values:
        raw_flags = values["type_enter_flags"]

        if not isinstance(
            raw_flags,
            list,
        ):
            raise ValueError("valid_actions.type_enter_flags " "must be a list.")

        values["type_enter_flags"] = tuple(raw_flags)

    try:
        return ValidActionsRunConfig(**values)

    except TypeError as exc:
        raise ValueError("Invalid 'valid_actions' " f"configuration: {exc}") from exc


def _read_plan_steps(
    value: object,
) -> tuple[str, ...] | None:
    if value is None:
        return None

    if not isinstance(value, list):
        raise TypeError("plan_steps must be null " "or a list of strings.")

    if not all(isinstance(step, str) for step in value):
        raise TypeError("Every plan step must be " "a string.")

    steps = tuple(step.strip() for step in value if step.strip())

    return steps or None


def _read_bool(
    data: Mapping[str, object],
    name: str,
    *,
    default: bool,
) -> bool:
    value = data.get(
        name,
        default,
    )

    if not isinstance(
        value,
        bool,
    ):
        raise TypeError(f"{name!r} must be boolean.")

    return value


def _read_positive_int(
    data: Mapping[str, object],
    name: str,
    *,
    default: int,
) -> int:
    value = data.get(
        name,
        default,
    )

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name!r} must be a " "positive integer.")

    return value


def _read_non_negative_float(
    data: Mapping[str, object],
    name: str,
    *,
    default: float,
) -> float:
    value = data.get(
        name,
        default,
    )

    if (
        isinstance(value, bool)
        or not isinstance(
            value,
            (int, float),
        )
        or value < 0
    ):
        raise ValueError(f"{name!r} must be a " "non-negative number.")

    return float(value)


def _validate_llm_config(
    config: LLMRunConfig,
) -> None:
    if config.client not in {
        "ollama_native",
        "openai_compatible",
    }:
        raise ValueError(
            "llm.client must be " "'ollama_native' or " "'openai_compatible'."
        )

    if config.num_ctx is not None and config.num_ctx <= 0:
        raise ValueError("llm.num_ctx must be a " "positive integer or null.")

    if config.timeout_seconds <= 0:
        raise ValueError("llm.timeout_seconds must " "be positive.")
