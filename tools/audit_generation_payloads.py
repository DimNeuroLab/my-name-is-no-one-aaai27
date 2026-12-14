#!/usr/bin/env python3
"""Audit request fields without issuing a model call or importing DSPy."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core_benchmark"))

from experiment.agent.request_payload import build_chat_payload  # noqa: E402


def config(model: str, max_tokens: int, temperature: float = 0.1, reasoning_effort=None):
    return SimpleNamespace(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        chat_template_kwargs=None,
    )


def inspect(name: str, cfg) -> dict[str, object]:
    payload = build_chat_payload(cfg, [{"role": "user", "content": "audit"}])
    return {
        "model": name,
        "snapshot": str(cfg.model),
        "configured_temperature": cfg.temperature,
        "temperature_sent": payload.get("temperature", "OMITTED"),
        "configured_reasoning_effort": cfg.reasoning_effort,
        "reasoning_effort_sent": payload.get("reasoning_effort", "OMITTED"),
        "max_tokens_field": "max_completion_tokens"
        if "max_completion_tokens" in payload
        else "max_tokens",
        "max_tokens_value": payload.get(
            "max_completion_tokens", payload.get("max_tokens")
        ),
    }


def main() -> int:
    rows = [
        inspect("GPT-4.1", config("gpt-4.1-2025-04-14", 20_000)),
        inspect("o3", config("o3-2025-04-16", 20_000, reasoning_effort="medium")),
        inspect("GPT-5-mini", config("gpt-5-mini-2025-08-07", 20_000)),
    ]

    gpt41_row, o3_row, gpt5_row = rows
    assert gpt41_row["temperature_sent"] == 0.1
    assert gpt41_row["max_tokens_field"] == "max_tokens"
    for row in (o3_row, gpt5_row):
        assert row["temperature_sent"] == "OMITTED"
        assert row["reasoning_effort_sent"] == "OMITTED"
        assert row["max_tokens_field"] == "max_completion_tokens"

    print("PASS: request-payload audit")
    for row in rows:
        print(
            f"  {row['model']}: temperature={row['temperature_sent']}; "
            f"reasoning_effort={row['reasoning_effort_sent']}; "
            f"{row['max_tokens_field']}={row['max_tokens_value']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
