from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol
from urllib import response
import requests

import openai


class LLMClientProtocol(Protocol):
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        reasoning_effort: str = "none",
    ) -> str:
        ...

@dataclass
class OllamaNativeLLMClient:
    """
    Uses Ollama's native /api/chat endpoint.

    Allows passing:
    - num_ctx
    - num_predict
    - temperature
    - top_p
    """

    model: str = os.getenv(
        "MODEL_NAME",
        "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL",
    )
    base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "64000"))
    timeout: int = 300

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        reasoning_effort: str = "none",  # ignored for native Ollama
    ) -> str:
        url = f"{self.base_url}/api/chat"
        print(f"LLMClient Configs: model={self.model}, num_ctx={self.num_ctx}, temperature={temperature}, top_p={top_p}, max_tokens={max_tokens}, reasoning_effort={reasoning_effort}")
        payload = {
            "model": self.model,
            "stream": False,
            "think": False if reasoning_effort == "none" else reasoning_effort,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_ctx": self.num_ctx,
                "num_predict": max_tokens,
            },
        }

        response = requests.post(url, json=payload, timeout=self.timeout)
        if not response.ok:
            print("Ollama status:", response.status_code)
            print("Ollama error:", response.text)
        response.raise_for_status()

        data = response.json()

        message = data.get("message", {})
        content = message.get("content", "")

        print(f"LLMClient: Ollama response: {message}")

        return content.strip()

@dataclass
class OpenAICompatibleLLMClient:
    """
    Works with:
    - Ollama OpenAI-compatible endpoint
    - LM Studio OpenAI-compatible endpoint
    - OpenAI API later if needed

    Currently uses old openai package style:
        openai.ChatCompletion.create(...)
    """

    model: str = os.getenv(
        "MODEL_NAME",
        "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL",
    )
    base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434") 
    api_key: str = os.getenv("OPENAI_API_KEY", "ollama")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        reasoning_effort: str = "none" #Optional parameter to control reasoning effort, can be "none", "low", "medium", or "high"
    ) -> str:
        openai.api_base = self.base_url.rstrip("/") + "/v1"
        openai.api_key = self.api_key

        response = openai.ChatCompletion.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_tokens,
            reasoning_effort=reasoning_effort
        )

        print(f"LLMClient: LLM response: {response['choices'][0]['message']}")
        return response["choices"][0]["message"]["content"].strip()


@dataclass
class MockLLMClient:
    response: str

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
    ) -> str:
        return self.response