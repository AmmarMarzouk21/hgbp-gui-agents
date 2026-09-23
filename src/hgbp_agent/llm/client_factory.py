

import os

from hgbp_agent.config.run_config import LLMRunConfig
from hgbp_agent.llm.llm_client import LLMClientProtocol, OllamaNativeLLMClient, OpenAICompatibleLLMClient

DEFAULT_MODEL = "hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL"

def build_llm_client(
    config: LLMRunConfig,
) -> LLMClientProtocol:
    
    model = (
        config.model
        or os.getenv("MODEL_NAME")
        or DEFAULT_MODEL
    )

    base_url = (
        config.base_url
        or os.getenv("LLM_BASE_URL")
        or "http://localhost:11434"
    )

    if config.num_ctx is not None:
        num_ctx = config.num_ctx
    else:
        num_ctx = int(
            os.getenv(
                "OLLAMA_NUM_CTX",
                "64000",
            )
        )

    api_key = (
        config.api_key
        or os.getenv("OPENAI_API_KEY")
        or "ollama"
    )
    if config.client == "ollama_native":
        return OllamaNativeLLMClient(
            model=model,
            base_url=base_url,
            num_ctx=num_ctx,
            timeout=config.timeout_seconds,
        )

    if config.client == "openai_compatible":
        return OpenAICompatibleLLMClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
        )

    raise ValueError(
        f"Unknown LLM client: {config.client}"
    )