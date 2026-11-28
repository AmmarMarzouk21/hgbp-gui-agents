
# System Architecture

The framework implements an LLM-based GUI agent using online Depth-First Search (DFS). It separates task planning, GUI observation, action generation, search control, and execution into independent modules.

The baseline provides the foundation for experimental variants investigating action prioritization, progress tracking, adaptive frontier management, and replanning.

## 1. Baseline Architecture

![Baseline Architecture](architecture/baseline.png)

The baseline architecture consists of the following modules:

- **Planner:** Generates an initial high-level plan based on the task instruction and initial observation.
- **State Observer:** Processes accessibility-tree observations, normalizes element identifiers, and identifies previously visited GUI states.
- **Action Generator:** Generates valid GUI action candidates through rule-based generation, followed by LLM-based filtering and ordering.
- **DFS Controller:** Manages explored states, unexplored actions, backtracking targets, and search termination.
- **Completion Detector:** Evaluates whether the task has been completed using the current observation and execution history.
- **Executor:** Executes GUI actions through WebArena and handles backtracking through environment reset and action replay.
- **Memory:** Maintains visited states, execution history, explored transitions, and failed paths.

### Execution Flow

1. The Planner generates an initial task plan.
2. The State Observer processes the current GUI observation.
3. The Completion Detector checks whether the task is complete.
4. The Action Generator generates candidate actions when a new state is encountered.
5. The DFS Controller selects an action for exploration or initiates backtracking.
6. The Executor executes the action, and the resulting state is observed.
7. The process continues until task completion or termination.

When backtracking is required, the Executor resets the environment and replays previously executed actions to reconstruct an earlier state.

## 2. Experimental Variants

The following variants extend the baseline DFS framework. Each implementation is maintained in a separate Git branch.

### 2.1 GUI-Order DFS

The GUI-Order variant preserves the original ordering of candidate actions after LLM-based filtering, instead of using the baseline's implicit LLM-based action ranking.

It uses the same baseline architecture.

**Branch:** `gui-order-dfs`

### 2.2 Progress Tracker

![Progress Tracker Architecture](architecture/tracker.png)

The Progress Tracker adds an LLM-based module that periodically evaluates task progress, recent interactions, and previously unsuccessful exploration paths.

Its assessments provide additional context to the Action Generator. The Tracker does not directly control backtracking or task completion.

**Branch:** `tracker`

### 2.3 Heuristic Action Prioritization

![Heuristic Scorer Architecture](architecture/heuristics.png)

The Heuristic Scorer separates action prioritization from action generation.

The Action Generator filters candidate actions, while the Heuristic Scorer assigns scores to the remaining candidates based on their estimated usefulness. The DFS Controller then explores actions according to these scores while retaining alternatives for backtracking.

The Tracker module is optional in this architecture:

- **`heuristics`:** Heuristic Scorer without Progress Tracker.
- **`tracker-heuristic`:** Heuristic Scorer combined with Progress Tracker.

### 2.4 Adaptive Frontier

The Adaptive Frontier variant extends Tracker-Heuristics by allowing the DFS Controller to reconsider unexplored actions when returning to previously visited states.

It uses updated execution context to regenerate candidate actions, retain existing unexplored alternatives, and reprioritize them through the Heuristic Scorer.

This allows previously overlooked actions to be introduced into the search frontier without abandoning the underlying DFS approach.

**Branch:** `adaptive-frontier`

### 2.5 Replanning

![Replanning Architecture](architecture/replanning.png)

The Replanning variant extends Tracker-Heuristics by allowing the Planner to revise the high-level task plan during execution.

Replanning can be triggered by Progress Tracker assessments or configurable exploration and backtracking thresholds.

When the plan changes, previously stored unexplored action lists are invalidated so that actions can be generated under the revised plan. Previously discovered states, transitions, and failure memory are preserved.

**Branch:** `replanning`

## 3. Implementation

The main components are located under `src/hgbp_agent/`:

- `modules/planning/` — Task planning
- `modules/state/` — GUI state representation and observation processing
- `modules/actions/` — Action generation, grounding, and rebinding
- `modules/controller/` — DFS search control
- `modules/execution/` — GUI interaction and recovery
- `modules/completion/` — Task completion detection
- `modules/memory/` — Search and execution memory
- `modules/tracking/` — Progress tracking (variant branches)
- `modules/heuristics/` — Heuristic action scoring (variant branches)

The `pipeline_runner.py` module coordinates the execution pipeline, while `config/pipeline.json` contains the configuration for each branch.

For installation and execution instructions, see the repository [README](../README.md).
