import os
import openai

MODEL = os.getenv(
    "MODEL_NAME",
    "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL",
)

openai.api_base = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
openai.api_key = os.getenv("OPENAI_API_KEY", "ollama")

response = openai.ChatCompletion.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": (
                "You are a WebArena text-based GUI agent. "
                "Return exactly one valid action. "
                "No reasoning. No markdown. No explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                "Task: sign in.\n\n"
                "Observation:\n"
                "[10] textbox Username\n"
                "[13] textbox Password\n"
                "[32] button Sign in\n\n"
                "Allowed actions:\n"
                "click [element_id]\n"
                "type [element_id] [text]\n"
                "scroll [up|down]\n"
                "go_back\n"
                "stop [answer]"
            ),
        },
    ],
    temperature=0,
    max_tokens=64,
)

print(response["choices"][0]["message"]["content"].strip())