# experiments/state_observer_webarena_smoke.py

from __future__ import annotations

from browser_env import ScriptBrowserEnv

from online_dfs_agent.env.webarena_adapter import WebArenaAdapter
from online_dfs_agent.modules.state.state_observer import StateObserver


TASK_CONFIG = "/home/ammar/projects/hgbp-gui-agents/experiments/shopping_admin_local.json"


def main() -> None:
    env = ScriptBrowserEnv(
        headless=False,
        observation_type="accessibility_tree",
        current_viewport_only=True,
        viewport_size={"width": 1280, "height": 720},
        sleep_after_execution=1.0,
    )

    adapter = WebArenaAdapter(env)
    observer = StateObserver()

    try:
        obs = adapter.reset(TASK_CONFIG)

        state = observer.to_state(
            observation=obs,
            info=adapter.last_info,
        )

        print("STATE ID:")
        print(state.state_id)

        print("\nTITLE:")
        print(state.title)

        print("\nURL:")
        print(state.url)

        print("\nNUMBER OF ELEMENT IDS:")
        print(len(state.element_ids))

        print("\nFIRST 30 ELEMENT IDS:")
        print(state.element_ids[:30])

        print("\nRAW OBSERVATION PREVIEW:")
        print(state.observation_text[:3000])

        print("\nCANONICAL OBSERVATION PREVIEW:")
        print(state.canonical_text[:3000])
        
        print("\nELEMENTS:")
        for element_id, element in list(state.elements.items()):
            print(f"Element ID: {element_id}, Name: {element.name}, Role: {element.role}, Depth: {element.depth}, Parent ID: {element.parent_id}, Children IDs: {element.children_ids}")

        assert state.state_id, "state_id is empty"
        assert state.observation_text, "observation_text is empty"
        assert state.canonical_text, "canonical_text is empty"
        assert len(state.element_ids) > 0, "No element IDs extracted"

        state_again = observer.to_state(
            observation=obs,
            info=adapter.last_info,
        )

        assert state.state_id == state_again.state_id, (
            "Same observation produced different state_id"
        )

        print("\nStateObserver WebArena smoke test passed.")

    finally:
        adapter.close()


if __name__ == "__main__":
    main()