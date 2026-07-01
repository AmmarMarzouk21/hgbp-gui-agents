from browser_env import ScriptBrowserEnv, create_id_based_action

CONFIG_FILE = "/home/ammar/projects/hgbp-gui-agents/experiments/shopping_admin_local.json"

env = ScriptBrowserEnv(
    headless=False,
    observation_type="accessibility_tree",
    current_viewport_only=True,
    viewport_size={"width": 1280, "height": 720},
    sleep_after_execution=1.5,
)

obs, info = env.reset(options={"config_file": CONFIG_FILE})

# actions = [
#     "type [10] [admin]",
#     "type [13] [admin1234]",
#     "click [32]",
# ]

# for action_str in actions:
#     action = create_id_based_action(action_str)
#     obs, reward, terminated, truncated, info = env.step(action)

# print("Final URL:", info["page"].url)
# print(obs["text"][:3000])
# print("Final Reward:", reward)
# print("Terminated:", terminated)
# print("Truncated:", truncated)
# print("Info:", info)
print("Info keys:", info.keys())
print("Info[page]: ", info["page"].url)
env.close()