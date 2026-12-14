"""Pure construction of chat-completions request payloads.

Kept separate from the DSPy-dependent runner so the historical request fields
can be audited without installing the full experiment environment.
"""
from __future__ import annotations

import re
from typing import Any


def build_chat_payload(
    model_config: Any,
    messages: list[dict],
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the exact chat-completions payload used by the archived runner.

    The configuration objects stored temperature 0.1 for all systems and
    reasoning effort ``medium`` for o3. The historical transport omitted both
    fields for GPT-5 and o-series models, so those calls used endpoint defaults.
    """

    model = str(model_config.model)
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if response_format is not None:
        payload["response_format"] = response_format

    if re.search(r"(^|/)(gpt-5|o\d)", model):
        payload["max_completion_tokens"] = model_config.max_tokens
        # Historical transport: no temperature and no reasoning_effort field.
    else:
        payload["max_tokens"] = model_config.max_tokens
        payload["temperature"] = model_config.temperature

    chat_kwargs = getattr(model_config, "chat_template_kwargs", None)
    if chat_kwargs is not None:
        payload["chat_template_kwargs"] = chat_kwargs
    return payload
