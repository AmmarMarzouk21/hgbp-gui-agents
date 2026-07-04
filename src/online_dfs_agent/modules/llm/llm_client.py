from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import openai


class LLMClientProtocol(Protocol):
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        ...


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
    base_url: str = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key: str = os.getenv("OPENAI_API_KEY", "ollama")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        openai.api_base = self.base_url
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
            max_tokens=max_tokens,
        )

        return response["choices"][0]["message"]["content"].strip()


@dataclass
class MockLLMClient:
    response: str

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        return self.response