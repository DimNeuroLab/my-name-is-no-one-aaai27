import json
import os
import re
from typing import Any
import urllib.error
import urllib.request

from experiment.task.task import Task
from experiment.agent.results_class import Results
from experiment.experiment_utils import ModelConfig
from experiment.experiment_configs import OutputFormat
from experiment.agent.planning_strategies import PlanningStrategy


from experiment.agent.request_payload import build_chat_payload


class Agent:
    """
    Sends tasks to an LLM and returns results.

    The strategy (PredictStrategy or CoTStrategy) builds the prompt messages
    using DSPy's ChatAdapter format. The Agent sends those messages via direct
    HTTP to the model's OpenAI-compatible endpoint, bypassing LiteLLM entirely.
    This gives reliable timeout control and works identically for all models.
    """

    def __init__(self, model_config: ModelConfig, strategy: type[PlanningStrategy]):
        self._model_config = model_config
        self._strategy = strategy()
        self._debug = os.environ.get("DEBUG_MODEL_INTERACTION", "1").lower() in {"1", "true", "yes", "on"}

    def solve(self, task: Task, output_format: OutputFormat) -> Results:
        messages = self._strategy.build_messages(task, output_format)
        content, finish_reason = self._call_api(messages)

        result = self._strategy.parse_response(content, output_format)
        if result is not None:
            result.finish_reason = finish_reason
            return result

        # Truncated at max_tokens: the (CoT) reasoning ran out of budget before emitting
        # solution_path. Retrying won't help — it just loops and truncates again — so
        # record a failed trial directly rather than paying for a second doomed call.
        if finish_reason == "length":
            return self._failed_result(content, finish_reason)

        # The model finished but didn't follow the [[ ## field ## ]] format (common for
        # weaker models like llama4). Mirror DSPy's ChatAdapter -> JSONAdapter fallback:
        # re-issue the request in JSON mode, which such models follow far more reliably.
        # json_object mode is safe here — JSONAdapter's prompt mentions "JSON" (required
        # by OpenAI) and the OpenAI-compatible local server supports it too.
        json_messages = self._strategy.build_json_messages(task, output_format)
        content, finish_reason = self._call_api(json_messages, response_format={"type": "json_object"})

        result = self._strategy.parse_json_response(content, output_format)
        if result is not None:
            result.finish_reason = finish_reason
            return result

        # Last-ditch: salvage a JSON object from the raw text. If even that fails, record
        # the trial as a failure (empty path) so it stays in the dataset instead of being
        # dropped — a dropped hard trial silently inflates the success rate.
        result = self._try_json_salvage(content, output_format)
        if result is not None:
            result.finish_reason = finish_reason
            return result
        return self._failed_result(content, finish_reason)

    # ------------------------------------------------------------------ #
    # HTTP transport                                                        #
    # ------------------------------------------------------------------ #

    def _call_api(self, messages: list[dict], response_format: dict[str, Any] | None = None) -> tuple[str, str | None]:
        payload = build_chat_payload(
            self._model_config, messages, response_format=response_format
        )

        data = self._post_chat_completion(payload)
        try:
            choice = data["choices"][0]
            content = (choice["message"]["content"] or "").strip()
            return content, choice.get("finish_reason")
        except Exception as exc:
            raise RuntimeError(f"Unexpected response shape: {data}") from exc

    def _post_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._model_config.effective_base_url + "/chat/completions"
        timeout = self._model_config.timeout_seconds or 600
        max_attempts = max(1, self._model_config.num_retries + 1)

        headers = {"Content-Type": "application/json"}
        if self._model_config.api_key:
            headers["Authorization"] = f"Bearer {self._model_config.api_key}"

        body = json.dumps(payload).encode("utf-8")

        if self._debug:
            print(f"\n===== REQUEST =====\nURL: {url}\n{json.dumps(payload, indent=2)}\n===== END =====\n")

        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            request = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    raw = response.read().decode("utf-8")
                    if self._debug:
                        print(f"\n===== RESPONSE (attempt {attempt}) =====\n{raw}\n===== END =====\n")
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                last_error = RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}")
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"Connection error: {exc.reason}")
            except TimeoutError:
                last_error = RuntimeError("Request timed out.")
            except json.JSONDecodeError as exc:
                last_error = RuntimeError(f"Invalid JSON response: {exc}")

        raise last_error or RuntimeError("Unknown error calling chat completions.")

    # ------------------------------------------------------------------ #
    # Fallback response parsing                                            #
    # ------------------------------------------------------------------ #

    def _try_json_salvage(self, content: str, output_format: OutputFormat) -> Results | None:
        """Best-effort: extract a JSON object from raw text. Returns None if nothing usable."""
        parsed = _extract_json(content)
        if not parsed:
            return None
        try:
            path = _normalize_path(parsed.get("solution_path"), output_format)
        except Exception:
            return None
        return Results(path=path, reasoning=parsed.get("reasoning", ""))

    def _failed_result(self, content: str, finish_reason: str | None) -> Results:
        """Record an unparseable/truncated response as a failed trial (empty path) instead
        of raising, so the run completes and the failure is counted rather than dropped.
        finish_reason == 'length' means the reasoning hit max_tokens without an answer."""
        print(
            f"[WARN] Recording failed trial (finish_reason={finish_reason!r}, len={len(content)} chars). "
            f"TAIL: {content[-200:]!r}"
        )
        # Preserve the raw partial response. It is the only evidence available
        # for diagnosing runaway reasoning, repetition, or failure to emit the
        # final field. Older runs discarded this text and cannot be recovered.
        return Results(path=None, reasoning=content, finish_reason=finish_reason)


# ------------------------------------------------------------------ #
# Module-level helpers (pure functions, no Agent state needed)        #
# ------------------------------------------------------------------ #

def _extract_json(content: str) -> dict[str, Any]:
    """Try progressively looser strategies to find a JSON object in the text."""
    # 1. Raw parse
    try:
        return json.loads(content)
    except Exception:
        pass

    # 2. Code-fenced block
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass

    # 3. First {...} in the text
    brace = re.search(r"\{[\s\S]*\}", content)
    if brace:
        try:
            return json.loads(brace.group(0))
        except Exception:
            pass

    return {}


def _normalize_path(raw: Any, output_format: OutputFormat) -> Any:
    if output_format == OutputFormat.IDS:
        return _to_id_list(raw)
    return _to_id_action_dict(raw)


def _to_id_list(raw: Any) -> list[int]:
    if isinstance(raw, str):
        raw = json.loads(raw)
    return [int(x) for x in raw]


def _to_id_action_dict(raw: Any) -> dict[int, list[int]]:
    if isinstance(raw, str):
        raw = json.loads(raw)
    return {
        int(k): [int(x) for x in v] if isinstance(v, list) else [int(v)]
        for k, v in raw.items()
    }
