"""Re-issue the archived calls with ``logprobs`` turned on.

The manifest stores ``messages_json`` verbatim, so replaying it sends prompts
that are byte-identical to the ones already analysed. Only the request flags
change. That keeps the logprob run on the same design as the behavioural one,
at the cost of one extra pass of calls.

The continuations will *not* match the archived text — temperature is 0.1, not
0, and OpenAI does not guarantee determinism even at 0. This run measures its
own generations, which is the correct thing to do anyway: the question is what
the model's distribution looks like while it plans, not whether a specific
string can be reproduced.

Results stream to JSONL and completed ``call_id``s are skipped on restart, so
an interrupted run resumes without repeating work.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any, Iterable
import urllib.error
import urllib.request

MODEL = "gpt-4.1-2025-04-14"
TEMPERATURE = 0.1
MAX_OUTPUT_TOKENS = 20_000
TOP_LOGPROBS = 20  # OpenAI's maximum
TIMEOUT = 900


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "ok":
                done.add(record["call_id"])
    return done


def post(payload: dict, base_url: str, api_key: str, timeout: int = TIMEOUT) -> dict:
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
    row: dict,
    base_url: str,
    api_key: str,
    retries: int = 3,
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """One call, returning the trimmed logprob payload."""

    payload = {
        "model": row.get("model", MODEL),
        "messages": json.loads(row["messages_json"]),
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        "seed": int(row.get("replicate", 0)) + 1,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
    }
    last_error = ""
    for attempt in range(1, retries + 2):
        started = time.time()
        try:
            data = post(payload, base_url, api_key)
            choice = data["choices"][0]
            content = ((choice.get("logprobs") or {}).get("content")) or []
            return {
                "call_id": row["call_id"],
                "status": "ok",
                "trial_id": row.get("trial_id"),
                "naming": row.get("naming"),
                "branch": row.get("branch"),
                "condition": row.get("condition"),
                "finish_reason": choice.get("finish_reason"),
                "response_text": choice["message"].get("content") or "",
                # Trimmed to what the measures need; the full payload is large.
                "logprobs": [
                    {
                        "token": item["token"],
                        "logprob": item["logprob"],
                        "top_logprobs": [
                            {"token": alt["token"], "logprob": alt["logprob"]}
                            for alt in (item.get("top_logprobs") or [])
                        ],
                    }
                    for item in content
                ],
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
            last_error = f"unexpected response shape: {exc}"
            break
        if attempt <= retries:
            time.sleep(min(90.0, 2.0**attempt + random.random()))
    return {"call_id": row["call_id"], "status": "error", "error": last_error}


def run(
    manifest_rows: Iterable[dict],
    out_path: Path,
    base_url: str,
    api_key: str,
    max_workers: int = 4,
    retries: int = 3,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    verbose: bool = True,
) -> int:
    """Execute the manifest, appending one JSON record per call."""

    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows = [dict(row) for row in manifest_rows]
    done = completed_ids(out_path)
    todo = [row for row in rows if row["call_id"] not in done]
    if verbose:
        print(f"{len(rows)} calls, {len(done)} already done, {len(todo)} to run")
    if not todo:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("a") as handle:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(call_once, row, base_url, api_key, retries, max_tokens): row
                for row in todo
            }
            for i, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                written += 1
                if verbose and (i % 10 == 0 or i == len(todo)):
                    print(f"  {i}/{len(todo)}", flush=True)
    return written


# ---------------------------------------------------------------------------
# Offline simulation
# ---------------------------------------------------------------------------


def simulate_call(
    row: dict,
    labels: list[str],
    adjacency: dict[str, list[str]],
    seed: int = 0,
    n_steps: int = 12,
    adjacency_bias: float = 0.75,
) -> dict:
    """Fabricate an API-shaped record so the pipeline can be tested offline.

    ``adjacency_bias`` controls how much probability mass sits on legal moves,
    which is exactly what ``adjacency_mass`` should recover. The tests use that
    to check the measure reads back what was put in.
    """

    rng = random.Random(seed)
    start = rng.choice(labels)
    walk = [start]
    for _ in range(n_steps):
        neighbours = list(adjacency.get(walk[-1], ())) or labels
        walk.append(rng.choice(neighbours))

    content = []
    for i, label in enumerate(walk):
        if i > 0:
            for piece in (" ", "->", " "):
                content.append(
                    {"token": piece, "logprob": -0.01, "top_logprobs": [
                        {"token": piece, "logprob": -0.01}]}
                )
        legal = list(adjacency.get(walk[i - 1], ())) if i > 0 else []
        others = [l for l in labels if l not in legal and l != label]
        rng.shuffle(others)
        alternatives = [label] + [l for l in legal if l != label][:8] + others[:8]

        weights = []
        for candidate in alternatives:
            if candidate == label:
                weights.append(1.0)
            elif candidate in legal:
                weights.append(adjacency_bias)
            else:
                weights.append(1.0 - adjacency_bias)
        total = sum(weights) or 1.0
        top = [
            {"token": " " + candidate, "logprob": math_log(weight / total)}
            for candidate, weight in zip(alternatives, weights)
        ]
        top.sort(key=lambda item: item["logprob"], reverse=True)
        content.append(
            {
                "token": " " + label,
                "logprob": math_log(weights[0] / total),
                "top_logprobs": top[:TOP_LOGPROBS],
            }
        )

    return {
        "call_id": row["call_id"],
        "status": "ok",
        "trial_id": row.get("trial_id"),
        "naming": row.get("naming"),
        "branch": row.get("branch"),
        "condition": row.get("condition"),
        "finish_reason": "stop",
        "response_text": "".join(item["token"] for item in content),
        "logprobs": content,
        "simulated": True,
    }


def math_log(value: float) -> float:
    import math

    return math.log(max(value, 1e-12))
