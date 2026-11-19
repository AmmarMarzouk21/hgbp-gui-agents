#!/usr/bin/env python3
"""Aggregate one folder of GUI-agent task runs into one aggregate.json.

Usage: python aggregate_results.py PATH_TO_FOLDER

Searches recursively inside that folder; one task ID is one task. A task_<id>
folder without task-result JSON is counted as unresolved, whether or not a
.log exists. Log-only files with recognizable task IDs also count.
One input folder is ONE experiment: no variant or configuration grouping is done.
The script never imputes missing metric values as zero.
Only the Python standard library is required.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUTPUT_NAME = "aggregate.json"
TASK_DIR_RE = re.compile(r"^task_(\d+)$")
TASK_FILE_RE = re.compile(r"(?:^|_)task_(\d+)\.(?:json|log)$")

# Compact set of metrics useful in the final analysis, including optional
# metrics recorded by only some agent variants. Non-listed raw counters are
# intentionally omitted from the report.
RAW_METRICS = (
    "agent_runtime_seconds", "recovery_runtime_seconds",
    "exploration_actions", "replay_actions", "total_environment_actions",
    "backtrack_count", "backtrack_depth_total", "max_backtrack_depth",
    "recovery_reset_count", "successful_recoveries", "replay_failures",
    "unique_states_visited", "max_search_depth", "final_path_length",
    "action_generation_calls", "candidate_actions_generated",
    "candidate_actions_considered", "selected_actions",
    # Variant-specific counters. Omit those absent from the supplied folder.
    "heuristic_scoring_calls", "heuristic_llm_calls", "heuristic_actions_scored",
    "frontier_reviews", "frontier_new_actions", "frontier_reordered",
    "replanning_attempts", "replanning_changes",
    "replanning_frontier_invalidations", "replanning_states_invalidated",
    "replanning_trigger_tracker", "replanning_trigger_backtracks",
    "replanning_trigger_actions",
)
LLM_METRICS = ("call_count", "prompt_tokens", "completion_tokens", "total_tokens", "runtime_seconds")
NO_TOTAL = {"max_backtrack_depth", "max_search_depth", "unique_states_visited", "final_path_length"}

# An event means 'counter > 0 in a recorded task'. These are observations;
# they do not establish that the mechanism caused or was needed for success.
EVENTS = {
    "backtracking_occurred": "backtrack_count",
    "heuristic_scoring_occurred": "heuristic_scoring_calls",
    "tracker_llm_called": "tracker_llm_calls",
    "frontier_review_occurred": "frontier_reviews",
    "frontier_added_actions": "frontier_new_actions",
    "frontier_reordering_occurred": "frontier_reordered",
    "replanning_attempted": "replanning_attempts",
    "plan_changed": "replanning_changes",
}
CONFIG_PATHS = {
    "max_dfs_decisions": ("max_dfs_decisions",),
    "state_difference_tolerance": ("recovery", "state_difference_tolerance"),
    "reset_docker_container": ("reset_docker_container",),
    "sleep_after_execution_seconds": ("sleep_after_execution_seconds",),
    "llm_model": ("llm", "model"),
    "action_generator_reasoning_effort": ("action_generator", "reasoning_effort"),
}


def get_path(value, path):
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def round_value(value):
    return round(value, 4) if value is not None else None


def ratio(a, b):
    return round(a / b, 6) if b else None


def summarize(values, *, total=True):
    """Summarize {task_id: number}; missing values never enter the divisor."""
    values = {tid: v for tid, v in values.items() if numeric(v)}
    if not values:
        return {
            "recorded_tasks": 0, "mean": None, "median": None,
            "min": None, "max": None,
            **({"total": None} if total else {}),
        }
    seq = list(values.values())
    result = {
        "recorded_tasks": len(seq),
        "mean": round_value(statistics.mean(seq)),
        "median": round_value(statistics.median(seq)),
        "min": min(seq), "max": max(seq),
    }
    if total:
        result["total"] = round_value(sum(seq))
    return result


def find_task_id_from_path(path):
    for part in reversed(path.parent.parts):
        m = TASK_DIR_RE.fullmatch(part)
        if m:
            return int(m.group(1))
    m = TASK_FILE_RE.search(path.name)
    return int(m.group(1)) if m else None


def collect(folder):
    tasks = {}
    for path in sorted(folder.rglob("*.json")):
        if path.name == OUTPUT_NAME:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot parse {path}: {exc}") from exc
        tid = get_path(data, ("task", "task_id"))
        if tid is None:
            continue  # suite_summary.json and other non-task JSONs
        if isinstance(tid, bool) or not isinstance(tid, (str, int)):
            raise ValueError(f"Invalid task ID {tid!r} in {path}")
        try:
            tid = int(tid)
        except ValueError as exc:
            raise ValueError(f"Invalid task ID {tid!r} in {path}") from exc
        slot = tasks.setdefault(tid, {"json": None, "logs": []})
        if slot["json"] is not None:
            raise ValueError(
                f"Two result JSONs for task {tid}: {slot['json'][0]} and {path}. "
                "Collect only one run per task ID."
            )
        slot["json"] = (path, data)

    for path in sorted(folder.rglob("*.log")):
        tid = find_task_id_from_path(path)
        if tid is not None:
            tasks.setdefault(tid, {"json": None, "logs": []})["logs"].append(path)

    # A task directory with neither a result JSON nor a log is still a
    # visible attempted task. Keep it unresolved, not silently omitted.
    for path in sorted(folder.rglob("task_*")):
        if path.is_dir():
            match = TASK_DIR_RE.fullmatch(path.name)
            if match:
                tasks.setdefault(int(match.group(1)), {"json": None, "logs": []})
    return tasks


def llm_module_usage(data):
    """Agent-phase module usage per task, or None when unavailable.

    If any call lacks token usage, that module's token total for the task
    is unknown, rather than a partial token total. No calls to a module
    within otherwise complete telemetry means a measured zero.
    """
    calls = data.get("llm_calls")
    if isinstance(calls, list):
        modules = defaultdict(list)
        for call in calls:
            if not isinstance(call, dict) or call.get("phase", "agent") != "agent":
                continue
            name = call.get("module")
            if isinstance(name, str) and name:
                modules[name].append(call)
        result = {}
        for name, rows in modules.items():
            entry = {"call_count": len(rows)}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "runtime_seconds"):
                vals = [r.get("duration_seconds" if key == "runtime_seconds" else key) for r in rows]
                entry[key] = sum(vals) if all(numeric(v) for v in vals) else None
            result[name] = entry
        return result

    telemetry = data.get("llm_metrics")
    by_module = get_path(telemetry, ("by_module",))
    if not isinstance(by_module, dict):
        return None
    eval_calls = get_path(telemetry, ("evaluation", "call_count"))
    # by_module is not agent-phase specific. Do not mix agent and evaluator
    # module costs if evaluator calls were included.
    if eval_calls != 0:
        return None
    result = {}
    for name, stats in by_module.items():
        if not isinstance(stats, dict):
            continue
        result[name] = {k: stats.get(k) if numeric(stats.get(k)) else None for k in LLM_METRICS}
    return result


def agent_llm_usage(data):
    summary = get_path(data, ("llm_metrics", "agent"))
    if not isinstance(summary, dict):
        overall = get_path(data, ("llm_metrics", "overall"))
        eval_calls = get_path(data, ("llm_metrics", "evaluation", "call_count"))
        if isinstance(overall, dict) and eval_calls == 0:
            summary = overall
    if isinstance(summary, dict):
        return {k: summary.get(k) for k in LLM_METRICS}

    calls = data.get("llm_calls")
    if not isinstance(calls, list):
        return None
    rows = [c for c in calls if isinstance(c, dict) and c.get("phase", "agent") == "agent"]
    result = {"call_count": len(rows)}
    for key in LLM_METRICS[1:]:
        vals = [r.get("duration_seconds" if key == "runtime_seconds" else key) for r in rows]
        result[key] = sum(vals) if all(numeric(v) for v in vals) else None
    return result


def outcome_name(data):
    value = get_path(data, ("result", "success"))
    return "success" if value is True else "failure" if value is False else "unresolved"


def termination_category(data):
    """Conservative labels based only on the recorded result, not root-cause guesses."""
    result = data.get("result") or {}
    outcome = outcome_name(data)
    status = str(result.get("validator_status") or "").lower()
    reason = str(result.get("reason") or "").lower()
    if outcome == "unresolved":
        return "unresolved_json"
    if "backtracking replay failed" in reason or "replay successor-state mismatch" in reason:
        return "replay_error"
    if "maximum dfs decisions reached" in reason:
        return "dfs_decision_limit"
    if "state exhausted" in reason or "search exhausted" in reason or "no backtracking target remains" in reason:
        return "search_exhausted"
    if status == "error":
        return "validator_error"
    if status == "fail":
        return "validator_fail"
    return "other_recorded_failure"


def event_summary(values, outcomes):
    known = {tid: v for tid, v in values.items() if numeric(v)}
    if not known:
        return None
    active_ids = sorted(tid for tid, v in known.items() if v > 0)
    inactive_ids = sorted(tid for tid, v in known.items() if v == 0)

    def outcome_counts(ids):
        return {
            "success": sum(outcomes[t] == "success" for t in ids),
            "failure": sum(outcomes[t] == "failure" for t in ids),
            "unresolved": sum(outcomes[t] == "unresolved" for t in ids),
        }

    return {
        "recorded_tasks": len(known),
        "tasks_with_event": len(active_ids),
        "outcomes_with_event": outcome_counts(active_ids),
        "success_task_ids_with_event": [
            tid for tid in active_ids if outcomes[tid] == "success"
        ],
        "outcomes_without_event": outcome_counts(inactive_ids),
    }


def ratio_of_sums(metrics, numerator, denominator):
    a, b = metrics.get(numerator, {}), metrics.get(denominator, {})
    common = a.keys() & b.keys()
    if not common:
        return None
    top = sum(a[t] for t in common)
    bottom = sum(b[t] for t in common)
    return {
        "value": ratio(top, bottom),
        "recorded_tasks": len(common),
    }


def replay_restoration_rate(metrics):
    # Mirrors RunMetrics.recovery_success_rate; this is a replay-operation
    # outcome, not the final task success rate.
    good = metrics.get("successful_recoveries", {})
    bad = metrics.get("replay_failures", {})
    shared = good.keys() & bad.keys()
    if not shared:
        return None
    succeeded = sum(good[t] for t in shared)
    failed = sum(bad[t] for t in shared)
    return {
        "value": ratio(succeeded, succeeded + failed),
        "recorded_tasks": len(shared),
    }


def main(folder):
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")
    tasks = collect(folder)
    if not tasks:
        raise SystemExit(f"No task results or task logs found in {folder}")

    outcomes = {}
    reasons = defaultdict(list)
    measures = defaultdict(dict)
    variants, run_ids = set(), set()
    configurations = defaultdict(set)
    validator_statuses = Counter()
    module_per_task = {}
    warnings = []
    missing_json_ids = []
    empty_task_ids = []

    for tid in sorted(tasks):
        entry = tasks[tid]
        if entry["json"] is None:
            outcomes[tid] = "unresolved"
            reasons["missing_json_with_log" if entry["logs"] else "missing_json_without_log"].append(tid)
            validator_statuses["missing_json"] += 1
            missing_json_ids.append(tid)
            if not entry["logs"]:
                empty_task_ids.append(tid)
            for log in entry["logs"]:
                m = re.match(r"(.+)_task_\d+$", log.stem)
                if m:
                    run_ids.add(m.group(1))
            continue

        path, data = entry["json"]
        if not isinstance(data, dict):
            raise ValueError(f"Invalid task JSON object in {path}")
        outcome = outcome_name(data)
        outcomes[tid] = outcome
        if outcome != "success":
            reasons[termination_category(data)].append(tid)
        path_tid = find_task_id_from_path(path)
        if path_tid is not None and path_tid != tid:
            raise ValueError(f"Task ID mismatch: path {path} indicates task {path_tid}, "
                             f"but JSON contains task {tid}")
        variant = get_path(data, ("experiment", "variant"))
        if variant is not None:
            variants.add(str(variant))
        run_id = data.get("run_id")
        if isinstance(run_id, str):
            run_ids.add(run_id.rsplit("_task_", 1)[0])
        validator_statuses[str(get_path(data, ("result", "validator_status")) or "missing")] += 1

        config = data.get("agent_config") or {}
        if not isinstance(config, dict):
            config = {}
        for name, keys in CONFIG_PATHS.items():
            value = get_path(config, keys)
            if value is not None:
                configurations[name].add(value)

        raw = data.get("metrics") or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid metrics object for task {tid}: {path}")
        for key in RAW_METRICS:
            val = raw.get(key)
            if numeric(val):
                measures[key][tid] = val
        decisions = get_path(data, ("result", "decisions"))
        if numeric(decisions):
            measures["dfs_decisions"][tid] = decisions

        llm = agent_llm_usage(data)
        if llm is not None:
            for k in LLM_METRICS:
                val = llm.get(k)
                if numeric(val):
                    measures[f"llm_{k}"][tid] = val
        module_stats = llm_module_usage(data)
        if module_stats is not None:
            module_per_task[tid] = module_stats
            tracker_is_enabled = bool(config.get("tracker"))
            if isinstance(config.get("features"), dict):
                tracker_is_enabled = bool(config["features"].get("use_tracker", tracker_is_enabled))
            if tracker_is_enabled or "tracker" in module_stats:
                tracker_calls = (module_stats.get("tracker") or {}).get("call_count", 0)
                if numeric(tracker_calls):
                    measures["tracker_llm_calls"][tid] = tracker_calls

        a, b, total = (raw.get(k) for k in ("exploration_actions", "replay_actions", "total_environment_actions"))
        if all(numeric(v) for v in (a, b, total)) and not math.isclose(a + b, total):
            warnings.append({"task_id": tid, "issue": "environment_actions != exploration_actions + replay_actions"})
        gen, considered = raw.get("candidate_actions_generated"), raw.get("candidate_actions_considered")
        if all(numeric(v) for v in (gen, considered)) and considered > gen:
            warnings.append({"task_id": tid, "issue": "candidate_actions_considered exceeds generated"})
        selected = raw.get("selected_actions")
        if all(numeric(v) for v in (selected, considered)) and selected > considered:
            warnings.append({"task_id": tid, "issue": "selected_actions exceeds considered candidates"})
        tokens = [measures.get(k, {}).get(tid) for k in ("llm_prompt_tokens", "llm_completion_tokens", "llm_total_tokens")]
        if all(numeric(v) for v in tokens) and not math.isclose(tokens[0] + tokens[1], tokens[2]):
            warnings.append({"task_id": tid, "issue": "llm_total_tokens differs from input + output"})
        if tid in module_per_task and tid in measures["llm_call_count"]:
            count = sum((s.get("call_count") or 0) for s in module_stats.values())
            if not math.isclose(count, measures["llm_call_count"][tid]):
                warnings.append({"task_id": tid, "issue": "per-module agent calls disagree with agent call_count"})
            module_tokens = [s.get("total_tokens") for s in module_stats.values()]
            agent_tokens = measures.get("llm_total_tokens", {}).get(tid)
            if numeric(agent_tokens) and all(numeric(v) for v in module_tokens):
                if not math.isclose(sum(module_tokens), agent_tokens):
                    warnings.append({"task_id": tid, "issue": "per-module agent tokens disagree with agent total_tokens"})

    task_count = len(tasks)
    ids = {state: sorted(t for t, state2 in outcomes.items() if state2 == state)
           for state in ("success", "failure", "unresolved")}
    metrics_out = {}
    keys = ("dfs_decisions", *RAW_METRICS, *(f"llm_{k}" for k in LLM_METRICS), "tracker_llm_calls")
    for key in keys:
        if not measures.get(key):
            continue   # omit a metric entirely if this folder never recorded it
        metrics_out[key] = summarize(measures[key], total=key not in NO_TOTAL)

    activities = {}
    for name, metric in EVENTS.items():
        event = event_summary(measures.get(metric, {}), outcomes)
        if event is not None:
            activities[name] = event

    # A small descriptive breakdown of observed costs by final task status.
    # These subsets can be systematically different in task difficulty.
    averages_by_outcome = {}
    averages_by_outcome_partial_coverage = {}
    outcome_counts = Counter(outcomes.values())
    for key in ("agent_runtime_seconds", "total_environment_actions",
                "llm_total_tokens", "dfs_decisions", "backtrack_count"):
        vals = measures.get(key, {})
        if not vals:
            continue
        group = {}
        missing_coverage = {}
        for outcome in ("success", "failure", "unresolved"):
            if not outcome_counts[outcome]:
                continue
            subset = [v for tid, v in vals.items() if outcomes[tid] == outcome]
            group[outcome] = round_value(statistics.mean(subset)) if subset else None
            if len(subset) < outcome_counts[outcome]:
                # Only show a coverage note when observations are missing.
                missing_coverage[outcome] = len(subset)
        if group:
            averages_by_outcome[key] = group
        if missing_coverage:
            averages_by_outcome_partial_coverage[key] = missing_coverage

    def named_ratio(name, top, bottom):
        value = ratio_of_sums(measures, top, bottom)
        if value is not None:
            derived[name] = value

    derived = {}
    named_ratio("recovery_runtime_fraction", "recovery_runtime_seconds", "agent_runtime_seconds")
    named_ratio("replay_actions_per_exploration_action", "replay_actions", "exploration_actions")
    named_ratio("mean_backtrack_depth_per_backtrack", "backtrack_depth_total", "backtrack_count")
    named_ratio("selected_actions_per_considered_candidate", "selected_actions", "candidate_actions_considered")
    named_ratio("considered_candidates_per_generation_call", "candidate_actions_considered", "action_generation_calls")
    named_ratio("llm_tokens_per_call", "llm_total_tokens", "llm_call_count")
    named_ratio("replanning_changes_per_attempt", "replanning_changes", "replanning_attempts")
    named_ratio("frontier_new_actions_per_review", "frontier_new_actions", "frontier_reviews")
    named_ratio("frontier_reordered_reviews_fraction", "frontier_reordered", "frontier_reviews")
    restoration = replay_restoration_rate(measures)
    if restoration is not None:
        derived["recorded_replay_restoration_success_rate"] = restoration

    # Flat module-cost summaries avoid repeating per-field dictionaries.
    # A field's recorded_tasks is shown only when it has partial coverage.
    llm_modules = {}
    all_module_names = sorted({name for stats in module_per_task.values() for name in stats})
    for module in all_module_names:
        stats = {
            "telemetry_tasks": len(module_per_task),
            "tasks_with_calls": sum(
                numeric((mods.get(module) or {}).get("call_count"))
                and (mods.get(module) or {}).get("call_count", 0) > 0
                for mods in module_per_task.values()
            ),
        }
        short_names = {
            "call_count": "calls", "total_tokens": "tokens",
            "prompt_tokens": "prompt_tokens",
            "completion_tokens": "completion_tokens",
            "runtime_seconds": "runtime_seconds",
        }
        for key in LLM_METRICS:
            per_task = {}
            for tid, modules in module_per_task.items():
                module_value = modules.get(module)
                value = 0 if module_value is None else module_value.get(key)
                if numeric(value):
                    per_task[tid] = value
            if not per_task:
                continue
            label = short_names[key]
            stats[f"{label}_total"] = round_value(sum(per_task.values()))
            if key in ("call_count", "total_tokens", "runtime_seconds"):
                stats[f"{label}_mean"] = round_value(statistics.mean(per_task.values()))
            if len(per_task) < len(module_per_task):
                stats[f"{label}_recorded_tasks"] = len(per_task)
        llm_modules[module] = stats

    configuration = {key: sorted(vals, key=str) for key, vals in configurations.items()}
    if len(variants) > 1:
        warnings.append({"issue": "Multiple variant names found in one input folder"})
    for key, vals in configuration.items():
        if len(vals) > 1:
            warnings.append({"issue": f"Multiple values of {key} found: {vals}"})

    result = {
        "source_folder": str(folder),
        "variants": sorted(variants),
        "run_ids": sorted(run_ids),
        "configuration": configuration,
        "tasks": {
            "total": task_count,
            "success": len(ids["success"]),
            "failure": len(ids["failure"]),
            "unresolved": len(ids["unresolved"]),
            "success_rate": ratio(len(ids["success"]), task_count),
            "resolved_success_rate": ratio(len(ids["success"]), len(ids["success"]) + len(ids["failure"])),
            "unresolved_ids": ids["unresolved"],
            "missing_json_ids": sorted(missing_json_ids),
            **({"no_json_or_log_ids": sorted(empty_task_ids)} if empty_task_ids else {}),
        },
        "termination_categories": {
            name: len(tids) for name, tids in sorted(reasons.items())
        },
        "metrics": metrics_out,
        "observed_activities": activities,
        "averages_by_outcome": averages_by_outcome,
        **({"averages_by_outcome_partial_coverage": averages_by_outcome_partial_coverage}
           if averages_by_outcome_partial_coverage else {}),
        "derived_ratios": derived,
        "llm_by_module": llm_modules,
        "audit": {
            "validator_status_counts": dict(sorted(validator_statuses.items())),
            "warnings": warnings,
        },
    }
    output = folder / OUTPUT_NAME
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}: {task_count} tasks, {len(ids['success'])} success, "
          f"{len(ids['failure'])} failure, {len(ids['unresolved'])} unresolved; "
          f"{len(warnings)} warnings")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python aggregate_results.py PATH_TO_FOLDER")
    main(sys.argv[1])
