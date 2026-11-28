
# Experimental Results

This directory contains execution logs and evaluation results from the development and evaluation of the GUI agent framework.

## Directory Structure

- `experiments/` — Individual task executions and their results.
- `logs/` — Development and debugging logs.
- `suites/` — Benchmark suite executions, task results, and evaluation summaries (where available).

## Result Files

- `.log` — Detailed execution traces, including GUI observations, selected actions, LLM responses, DFS decisions, and backtracking.
- `.json` — Structured execution results containing task outcomes, configurations, and evaluation metrics.
- Suite summaries — Aggregated results across multiple tasks.

## Evaluation

The framework is evaluated on the Shopping Admin environment of the WebArena benchmark.

- **Development set:** 44 tasks.
- **Final evaluation:** 182 tasks.
- **Primary model:** GPT-OSS-20B.

The evaluation measures task success, exploration actions, backtracking and recovery behavior, execution time, and LLM usage.

## Experimental Variants

Different experimental implementations and their results are maintained in separate Git branches:

- `baseline`
- `gui-order-dfs`
- `tracker`
- `heuristics`
- `tracker-heuristic`
- `adaptive-frontier`
- `replanning`