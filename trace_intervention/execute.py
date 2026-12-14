"""API execution with per-call checkpointing.

Transport mirrors ``experiment/agent/agent.py`` (plain ``urllib`` against the
OpenAI-compatible endpoint, no extra dependency) with one deliberate change:
retries back off exponentially instead of re-posting immediately.

Resume semantics: a ``call_id`` is skipped only when a *successful* record for
it already exists. Failed calls are retried on the next run rather than being
silently treated as done.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import pandas as pd

from analysis.trace_intervention.config import (
    MAX_OUTPUT_TOKENS,
    REQUEST_TIMEOUT_SECONDS,
    TEMPERATURE,
)
from analysis.trace_intervention.sources import Source

DEFAULT_BASE_URL = "https://api.openai.com/v1"

# Rough public list prices for gpt-4.1, USD per million tokens, used only for
# the pre-flight estimate that is printed before any money is spent.
PRICE_INPUT_PER_MTOK = 2.0
PRICE_OUTPUT_PER_MTOK = 8.0


def completed_call_ids(path: Path) -> set[str]:
    """Call ids with a stored successful response."""

    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "ok":
                done.add(record["call_id"])
    return done


def load_responses(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    # Later successful attempts supersede earlier failures for the same call.
    frame["_rank"] = (frame["status"] == "ok").astype(int)
    frame = (
        frame.sort_values(["call_id", "_rank"])
        .drop_duplicates("call_id", keep="last")
        .drop(columns="_rank")
    )
    return frame.reset_index(drop=True)


class Progress:
    """Live progress with the running bill, computed from reported usage.

    The cost line is the actual spend so far, not the estimate, so a run that
    is drifting away from the projection is visible while it is still cheap to
    stop.
    """

    BAR_WIDTH = 28

    def __init__(self, total: int, already_done: int = 0) -> None:
        self.total = total
        self.offset = already_done
        self.done = 0
        self.ok = 0
        self.failed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.truncated = 0
        self.started = time.time()
        self.lock = threading.Lock()
        self.tty = sys.stdout.isatty()

    @property
    def cost(self) -> float:
        return (
            self.prompt_tokens / 1e6 * PRICE_INPUT_PER_MTOK
            + self.completion_tokens / 1e6 * PRICE_OUTPUT_PER_MTOK
        )

    def update(self, record: dict) -> None:
        with self.lock:
            self.done += 1
            if record.get("status") == "ok":
                self.ok += 1
                self.prompt_tokens += record.get("prompt_tokens") or 0
                self.completion_tokens += record.get("completion_tokens") or 0
                self.truncated += record.get("finish_reason") == "length"
            else:
                self.failed += 1
            self._render()

    def _render(self) -> None:
        fraction = self.done / max(1, self.total)
        filled = int(self.BAR_WIDTH * fraction)
        bar = "█" * filled + "░" * (self.BAR_WIDTH - filled)
        elapsed = time.time() - self.started
        remaining = elapsed / self.done * (self.total - self.done) if self.done else 0.0
        parts = [
            f"[{bar}] {fraction * 100:3.0f}%",
            f"{self.done}/{self.total}",
            f"ok {self.ok}",
        ]
        if self.failed:
            parts.append(f"fail {self.failed}")
        if self.truncated:
            parts.append(f"hit-limit {self.truncated}")
        parts += [
            f"{fmt_duration(elapsed)} elapsed",
            f"~{fmt_duration(remaining)} left",
            f"${self.cost:.2f}",
        ]
        line = "  ".join(parts)
        if self.tty:
            sys.stdout.write("\r\033[2K" + line)
            sys.stdout.flush()
        elif self.done % 25 == 0 or self.done == self.total:
            print(line, flush=True)

    def finish(self) -> None:
        if self.tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
        mean_out = self.completion_tokens / max(1, self.ok)
        print(
            f"Done in {fmt_duration(time.time() - self.started)}. "
            f"{self.ok} ok, {self.failed} failed. "
            f"Mean output {mean_out:,.0f} tokens/call. "
            f"Actual spend this session: ${self.cost:.2f}."
        )
        if self.truncated:
            print(
                f"{self.truncated} response(s) hit the output limit. That is a "
                "recorded outcome (`truncated`), not an error."
            )


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def estimate_cost(manifest: pd.DataFrame, assumed_output_tokens: int = 2_500) -> dict:
    prompt_tokens = float(manifest["approx_prompt_tokens"].sum())
    output_tokens = float(len(manifest) * assumed_output_tokens)
    return {
        "calls": len(manifest),
        "prompt_tokens": prompt_tokens,
        "assumed_output_tokens": output_tokens,
        "estimated_usd": prompt_tokens / 1e6 * PRICE_INPUT_PER_MTOK
        + output_tokens / 1e6 * PRICE_OUTPUT_PER_MTOK,
    }


def post_chat_completion(
    payload: dict[str, Any], base_url: str, api_key: str, timeout: int
) -> dict[str, Any]:
    request = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def call_once(
    row: pd.Series,
    base_url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    payload = {
        "model": row["model"],
        "messages": json.loads(row["messages_json"]),
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Best-effort reproducibility; OpenAI does not guarantee determinism.
        "seed": int(row["replicate"]) + 1,
    }
    last_error = ""
    for attempt in range(1, retries + 2):
        started = time.time()
        try:
            data = post_chat_completion(payload, base_url, api_key, timeout)
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return {
                "call_id": row["call_id"],
                "status": "ok",
                "response_text": choice["message"].get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "response_id": data.get("id"),
                "system_fingerprint": data.get("system_fingerprint"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "latency_seconds": time.time() - started,
                "attempt": attempt,
            }
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            last_error = f"HTTP {exc.code}: {body}"
            if exc.code in {400, 401, 403, 404}:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        except (KeyError, IndexError) as exc:
            last_error = f"Unexpected response shape: {exc}"
            break
        if attempt <= retries:
            time.sleep(min(90.0, 2.0**attempt + random.random()))
    return {
        "call_id": row["call_id"],
        "status": "error",
        "error": last_error,
        "attempt": retries + 1,
    }


def execute_manifest(
    manifest: pd.DataFrame,
    output_path: Path,
    *,
    max_workers: int = 4,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    retries: int = 4,
    base_url: str | None = None,
) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    base_url = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL

    done = completed_call_ids(output_path)
    pending = manifest[~manifest.call_id.isin(done)]
    print(f"Completed already: {len(done)}. Pending: {len(pending)}.")
    if pending.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    progress = Progress(len(pending), already_done=len(done))

    def write(record: dict) -> None:
        with lock:
            with output_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                call_once,
                row,
                base_url,
                api_key,
                temperature,
                max_tokens,
                timeout,
                retries,
            )
            for _, row in pending.iterrows()
        ]
        for future in as_completed(futures):
            record = future.result()
            write(record)
            progress.update(record)
    progress.finish()
    if progress.failed:
        print(
            f"{progress.failed} call(s) failed. Re-run the same command to retry "
            "just those; completed calls are skipped."
        )


# ---------------------------------------------------------------------------
# Offline simulation
# ---------------------------------------------------------------------------


def simulate_manifest(
    manifest: pd.DataFrame, sources: dict[str, Source], output_path: Path
) -> None:
    """Generate fake responses so the scoring and statistics can be tested offline.

    Every record is stamped ``simulated`` and written to a separate directory.
    This exists to prove the pipeline end to end without spending anything; it
    is not a model of GPT-4.1 and its numbers mean nothing.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in manifest.itertuples():
            source = sources[row.source_id]
            rng = random.Random(f"{row.call_id}")
            graph = source.graph
            path = list(source.anchor.path)
            # Occasionally take the injected false edge, more often on the
            # branch that suggests it, so the manipulation checks are exercised.
            takes_false = rng.random() < (0.35 if row.branch == "false_connection" else 0.03)
            if takes_false:
                path.append(source.false_target)
            elif rng.random() < (0.6 if row.branch == "partial_rescue" else 0.3):
                path.append(source.true_target)
            for _ in range(rng.randint(0, 8)):
                options = [
                    node
                    for node in graph.adjacency.get(path[-1], ())
                    if node not in path
                ]
                if not options:
                    break
                path.append(rng.choice(options))
            arrows = " → ".join(path)
            text = (
                f"Continuing on. Let me try {arrows}. "
                f"Checking it once more: {arrows}. That looks workable.\n\n"
                "[[ ## solution_path ## ]]\n"
                f"{json.dumps(path)}\n"
                "[[ ## completed ## ]]"
            )
            handle.write(
                json.dumps(
                    {
                        "call_id": row.call_id,
                        "status": "ok",
                        "simulated": True,
                        "response_text": text,
                        "finish_reason": "length" if rng.random() < 0.06 else "stop",
                        "prompt_tokens": int(row.approx_prompt_tokens),
                        "completion_tokens": len(text) // 4,
                        "total_tokens": int(row.approx_prompt_tokens) + len(text) // 4,
                        "latency_seconds": 0.0,
                        "attempt": 1,
                    }
                )
                + "\n"
            )
