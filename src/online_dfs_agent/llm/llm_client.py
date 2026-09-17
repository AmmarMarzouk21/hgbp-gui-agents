from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Protocol

import openai
import requests

from online_dfs_agent.llm.llm_telemetry import (
    LLMTelemetry,
)


class LLMClientProtocol(Protocol):
    model: str
    telemetry: LLMTelemetry

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        reasoning_effort: str = "none",
        module: str = "unknown",
        phase: str = "agent",
    ) -> str:
        ...

    def public_config(
        self,
    ) -> dict[str, object]:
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
    telemetry: LLMTelemetry = field(
        default_factory=LLMTelemetry,
        repr=False,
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
        reasoning_effort: str = "none", 
        module: str = "unknown",
        phase: str = "agent",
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
        
        start_time = time.perf_counter()
        content = ""

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

            data = response.json()

            message = data.get("message", {})
            content = message.get("content", "")
            
            print(f"LLMClient: Ollama response: {message}")

            prompt_tokens = data.get(
                "prompt_eval_count"
            )
            completion_tokens = data.get(
                "eval_count"
            )

            total_tokens = None

            if (
                isinstance(prompt_tokens, int)
                and isinstance(completion_tokens, int)
            ):
                total_tokens = (
                    prompt_tokens
                    + completion_tokens
                )

        except Exception as exc:
            self.telemetry.add(
                module=module,
                phase=phase,
                client="ollama_native",
                model=self.model,
                duration_seconds=(
                    time.perf_counter() - start_time
                ),
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                prompt_chars=(
                    len(system_prompt)
                    + len(user_prompt)
                ),
                response_chars=len(content),
                success=False,
                error=str(exc),
            )
            raise

        self.telemetry.add(
            module=module,
            phase=phase,
            client="ollama_native",
            model=self.model,
            duration_seconds=(
                time.perf_counter() - start_time
            ),
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            prompt_chars=(
                len(system_prompt)
                + len(user_prompt)
            ),
            response_chars=len(content),
            prompt_tokens=(
                prompt_tokens
                if isinstance(prompt_tokens, int)
                else None
            ),
            completion_tokens=(
                completion_tokens
                if isinstance(completion_tokens, int)
                else None
            ),
            total_tokens=total_tokens,
        )

        return content.strip()


    def public_config(
        self,
    ) -> dict[str, object]:
        return {
            "client": "ollama_native",
            "model": self.model,
            "base_url": self.base_url,
            "num_ctx": self.num_ctx,
            "timeout_seconds": self.timeout,
        }
        

@dataclass
class OpenAICompatibleLLMClient:
    """
    OpenAI-compatible chat client.

    Works with compatible endpoints such as:
    - Ollama OpenAI-compatible API
    - LM Studio
    - OpenAI-compatible model servers

    LLM call timing and usage are recorded in telemetry.
    """

    model: str = os.getenv(
        "MODEL_NAME",
        "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL",
    )

    telemetry: LLMTelemetry = field(
        default_factory=LLMTelemetry,
        repr=False,
    )

    base_url: str = os.getenv(
        "LLM_BASE_URL",
        "http://localhost:11434",
    )

    api_key: str = os.getenv(
        "OPENAI_API_KEY",
        "ollama",
    )

    timeout: int = 300

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        reasoning_effort: str = "none",
        module: str = "unknown",
        phase: str = "agent",
    ) -> str:
        openai.api_base = (
            self.base_url.rstrip("/")
            + "/v1"
        )
        openai.api_key = self.api_key

        print(
            "LLMClient Configs: "
            f"model={self.model}, "
            f"temperature={temperature}, "
            f"top_p={top_p}, "
            f"max_tokens={max_tokens}, "
            f"reasoning_effort={reasoning_effort}"
        )

        start_time = time.perf_counter()
        content = ""

        try:
            response = (
                openai.ChatCompletion.create(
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
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    request_timeout=self.timeout,
                )
            )

            message = response[
                "choices"
            ][0]["message"]

            content = (
                message.get(
                    "content",
                    "",
                )
                or ""
            )

            print(
                "LLMClient: "
                "OpenAI-compatible response:",
                message,
            )

            usage = response.get(
                "usage",
                {},
            )

            prompt_tokens = usage.get(
                "prompt_tokens"
            )

            completion_tokens = usage.get(
                "completion_tokens"
            )

            total_tokens = usage.get(
                "total_tokens"
            )

        except Exception as exc:
            self.telemetry.add(
                module=module,
                phase=phase,
                client="openai_compatible",
                model=self.model,
                duration_seconds=(
                    time.perf_counter()
                    - start_time
                ),
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                reasoning_effort=(
                    reasoning_effort
                ),
                prompt_chars=(
                    len(system_prompt)
                    + len(user_prompt)
                ),
                response_chars=len(content),
                success=False,
                error=str(exc),
            )

            raise

        self.telemetry.add(
            module=module,
            phase=phase,
            client="openai_compatible",
            model=self.model,
            duration_seconds=(
                time.perf_counter()
                - start_time
            ),
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            reasoning_effort=(
                reasoning_effort
            ),
            prompt_chars=(
                len(system_prompt)
                + len(user_prompt)
            ),
            response_chars=len(content),
            prompt_tokens=(
                prompt_tokens
                if isinstance(
                    prompt_tokens,
                    int,
                )
                else None
            ),
            completion_tokens=(
                completion_tokens
                if isinstance(
                    completion_tokens,
                    int,
                )
                else None
            ),
            total_tokens=(
                total_tokens
                if isinstance(
                    total_tokens,
                    int,
                )
                else None
            ),
        )

        return content.strip()

    def public_config(
        self,
    ) -> dict[str, object]:
        return {
            "client": "openai_compatible",
            "model": self.model,
            "base_url": self.base_url,
            "num_ctx": None,
            "timeout_seconds": self.timeout,
            "api_key_configured": bool(
                self.api_key
            ),
        }



@dataclass
class MockLLMClient:
    response: str
    model: str = "mock"

    telemetry: LLMTelemetry = field(
        default_factory=LLMTelemetry,
        repr=False,
    )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        reasoning_effort: str = "none",
        module: str = "unknown",
        phase: str = "agent",
    ) -> str:
        return self.response

    def public_config(
        self,
    ) -> dict[str, object]:
        return {
            "client": "mock",
            "model": self.model,
        }