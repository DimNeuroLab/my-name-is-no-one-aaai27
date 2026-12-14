import os
from experiment.experiment_utils import ModelConfig
from experiment.experiment_configs import Model

# URL of the local Ollama server
_LOCAL_SERVER_URL = os.environ.get("LOCAL_SERVER_URL", "http://localhost:11434/v1")


# ── Local models (Ollama) ──────────────────────────────────────────────────────

def qwen(thinking: bool = False, timeout: int = 6000, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.QWEN35,
        api_key=os.environ.get("LOCAL_API_KEY", ""),
        base_url=_LOCAL_SERVER_URL,
        max_tokens=25000,
        temperature=0.1,
        chat_template_kwargs={"enable_thinking": thinking},
        timeout_seconds=timeout,
        num_retries=retries,
    )


def llama3(timeout: int = 6000, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.LLAMA3,
        api_key=os.environ.get("LOCAL_API_KEY", ""),
        base_url=_LOCAL_SERVER_URL,
        max_tokens=25000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def llama4(timeout: int = 6000, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.LLAMA4,
        api_key=os.environ.get("LOCAL_API_KEY", ""),
        base_url=_LOCAL_SERVER_URL,
        max_tokens=50000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def gpt_oss(timeout: int = 6000, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GPT_OSS,
        api_key=os.environ.get("LOCAL_API_KEY", ""),
        base_url=_LOCAL_SERVER_URL,
        max_tokens=25000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def gpt_oss_large(timeout: int = 6000, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GPT_OSS_LARGE,
        api_key=os.environ.get("LOCAL_API_KEY", ""),
        base_url=_LOCAL_SERVER_URL,
        max_tokens=25000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


# ── OpenAI models ──────────────────────────────────────────────────────────────

def gpt41(timeout: int = 600, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GPT41,
        api_key=os.environ.get("OPENAI_API_KEY"),
        max_tokens=20000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def gpt4o(timeout: int = 600, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GPT4o,
        api_key=os.environ.get("OPENAI_API_KEY"),
        max_tokens=5000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def gpt4o_mini(timeout: int = 600, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GPT4O_MINI,
        api_key=os.environ.get("OPENAI_API_KEY"),
        max_tokens=5000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def gpt5_mini(timeout: int = 600, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GPT5_MINI,
        api_key=os.environ.get("OPENAI_API_KEY"),
        max_tokens=20000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )


def o3(reasoning_effort: str = "medium", timeout: int = 600, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.O3,
        api_key=os.environ.get("OPENAI_API_KEY"),
        max_tokens=20000,
        temperature=0.1,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout,
        num_retries=retries,
    )


# ── Google models ──────────────────────────────────────────────────────────────

def gemini_flash(timeout: int = 600, retries: int = 0) -> ModelConfig:
    return ModelConfig(
        model=Model.GEMINI_FLASH_25,
        api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
        max_tokens=5000,
        temperature=0.1,
        timeout_seconds=timeout,
        num_retries=retries,
    )
