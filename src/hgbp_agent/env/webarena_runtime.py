

from collections.abc import Mapping
import json
from pathlib import Path

from browser_env import ScriptBrowserEnv
from hgbp_agent.config.run_config import WebArenaRunConfig


def load_webarena_task_config(
    *,
    task_id: int,
    webarena_root: Path,
) -> dict[str, object]:
    source_config = (
        webarena_root
        / "config_files"
        / f"{task_id}.json"
    )

    if not source_config.exists():
        raise FileNotFoundError(
            f"WebArena task config not found: {source_config}"
        )

    with source_config.open(
        "r",
        encoding="utf-8",
    ) as file:
        task_config = json.load(file)

    if not isinstance(task_config, dict):
        raise ValueError(
            f"Task config must be a JSON object: {source_config}"
        )

    return task_config


def render_task_instruction(
    task_config: Mapping[str, object],
) -> str:
    # Some WebArena configs may already contain
    # the completely rendered instruction.
    intent = task_config.get("intent")

    if (
        isinstance(intent, str)
        and intent.strip()
    ):
        return intent.strip()

    template = task_config.get(
        "intent_template"
    )

    if not isinstance(template, str):
        raise KeyError(
            "Task config contains neither a valid "
            "'intent' nor 'intent_template'."
        )

    variables = task_config.get(
        "instantiation_dict",
        {},
    )

    if not isinstance(variables, dict):
        raise ValueError(
            "WebArena task 'instantiation_dict' "
            "must be a dictionary."
        )

    rendered = template

    for name, value in variables.items():
        rendered = rendered.replace(
            f"{{{{{name}}}}}",
            str(value),
        )

    if "{{" in rendered or "}}" in rendered:
        raise ValueError(
            "WebArena task instruction still contains "
            f"unresolved template variables: {rendered}"
        )

    return rendered


def write_runtime_task_config(
    *,
    task_config: Mapping[str, object],
    task_id: int,
    webarena_root: Path,
    runtime_directory: Path,
) -> Path:
    runtime_config = dict(task_config)

    storage_state = runtime_config.get("storage_state")

    if isinstance(storage_state, str) and storage_state:
        storage_path = Path(storage_state)

        if not storage_path.is_absolute():
            storage_path = (
                webarena_root / storage_path
            ).resolve()

        runtime_config["storage_state"] = str(
            storage_path
        )

    runtime_config_path = (
        runtime_directory
        / f"webarena_task_{task_id}.json"
    )

    runtime_config_path.write_text(
        json.dumps(
            runtime_config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return runtime_config_path


def make_env(
    config: WebArenaRunConfig,
) -> ScriptBrowserEnv:
    return ScriptBrowserEnv(
        headless=config.headless,
        observation_type=config.observation_type,
        current_viewport_only=config.current_viewport_only,
        viewport_size={
            "width": config.viewport_width,
            "height": config.viewport_height,
        },
        sleep_after_execution=config.sleep_after_execution_seconds,
    )