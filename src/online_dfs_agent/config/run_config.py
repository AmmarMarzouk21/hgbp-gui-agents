from dataclasses import dataclass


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
    max_selected_actions: int = 10


@dataclass(frozen=True)
class StateObserverRunConfig:
    hash_size: int = 16
    strip_element_ids_from_state_id: bool = True
    strip_focus_flags: bool = True


@dataclass(frozen=True)
class RecoveryRunConfig:
    reset_trace_on_backtrack: bool = True
    stop_replay_if_env_done: bool = True
    state_difference_tolerance: float = 0.05