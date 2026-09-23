from attr import dataclass
from typing import Any
import time

from hgbp_agent.env.webarena_adapter import WebArenaAdapter
from hgbp_agent.modules.memory.episode_trace import EpisodeTrace

@dataclass(frozen=True)
class WebArenaEvaluationResult:
    score: float | None
    runtime_seconds: float
    error: str | None = None
    
    
def evaluate_webarena_run(
    *,
    adapter: WebArenaAdapter,
    episode_trace: EpisodeTrace,
    final_answer: str | None,
) -> WebArenaEvaluationResult:
    trajectory = episode_trace.to_webarena_trajectory(
        final_answer=final_answer,
    )

    start_time = time.perf_counter()

    try:
        score = adapter.evaluate_success(
            trajectory
        )
    except Exception as exc:
        error_message = str(exc).strip()

        if not error_message:
            error_message = (
                f"{type(exc).__name__}: "
                f"{exc!r}"
            )

        return WebArenaEvaluationResult(
            score=None,
            runtime_seconds=(
                time.perf_counter()
                - start_time
            ),
            error=error_message,
        )

    return WebArenaEvaluationResult(
        score=score,
        runtime_seconds=(
            time.perf_counter() - start_time
        ),
    )