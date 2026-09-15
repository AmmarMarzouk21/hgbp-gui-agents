from attr import dataclass
from typing import Any
import time

from online_dfs_agent.env.webarena_adapter import WebArenaAdapter
from online_dfs_agent.modules.memory.episode_trace import EpisodeTrace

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

    start_time = time.time()

    try:
        score = adapter.evaluate_success(
            trajectory
        )
    except Exception as exc:
        return WebArenaEvaluationResult(
            score=None,
            runtime_seconds=(
                time.time() - start_time
            ),
            error=str(exc),
        )

    return WebArenaEvaluationResult(
        score=score,
        runtime_seconds=(
            time.time() - start_time
        ),
    )