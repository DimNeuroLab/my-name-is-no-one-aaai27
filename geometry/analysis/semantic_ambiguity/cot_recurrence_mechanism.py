from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
import os
import re
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
import statsmodels.api as sm
import statsmodels.formula.api as smf


# The representation panel mirrors v11.5/v11.7. Task spread is the focal term;
# the remaining variables are used for the distributed-suppression diagnostic.
FOCAL = "z_task_context_spread"
BLOCKS: dict[str, tuple[str, ...]] = {
    "energy": ("z_energy_distance",),
    "knn": ("z_knn_mixing",),
    "relative_shift": ("z_relative_shift",),
    "shift_spread": (
        "z_generic_spread",
        "z_centroid_shift",
        "z_shift_x_generic_spread",
    ),
}

DEFAULT_TRACE_CONTROLS = (
    "z_total_rewards",
    "z_grid_nodes",
)

DEFAULT_INTERVENTION_CONTRASTS = (
    ("recurrence_injection", "control"),
    ("state_anchor", "control"),
    ("partial_rescue", "control"),
    ("false_connection", "control"),
    ("none", "control"),
)

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
ARROW_RE = re.compile(r"\s*(?:→|->|⇒|=>|—>|⟶)\s*")
ARROW_PATH_RE = re.compile(
    r"(?P<path>(?:[A-Za-z][A-Za-z'\-]*|\d+)(?:\s*(?:→|->|⇒|=>|—>|⟶)\s*(?:[A-Za-z][A-Za-z'\-]*|\d+)){1,})"
)


@dataclass(frozen=True)
class RepetitionConfig:
    min_sentence_tokens: int = 5
    min_ngram: int = 4
    min_repeated_span: int = 8
    severe_loop_min_span: int = 80
    severe_loop_min_fraction: float = 0.08
    severe_loop_min_sentence_block: int = 10
    severe_loop_min_suffix_span: int = 40
    min_sentence_gap: int = 2
    semantic_threshold: float = 0.92
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_enabled: bool = False


@dataclass(frozen=True)
class JoinSpec:
    trace_columns: tuple[str, ...]
    decision_columns: tuple[str, ...]
    label: str


def _stable_hash(text: str, seed: int = 0) -> int:
    payload = f"{seed}::{text}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def _safe_float(value: object) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def _safe_exp(value: float) -> float:
    return float(math.exp(np.clip(float(value), -700.0, 700.0)))


def _normal_p(z: float) -> float:
    return float(2.0 * norm.sf(abs(float(z)))) if np.isfinite(z) else np.nan


def _normalise_text(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


def _tokenise(text: object) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(_normalise_text(text))]


def _sentences(text: object, min_tokens: int) -> list[str]:
    raw = [piece.strip() for piece in SENTENCE_SPLIT_RE.split(_normalise_text(text))]
    return [piece for piece in raw if len(_tokenise(piece)) >= min_tokens]


def _normalised_sentence(text: str) -> str:
    return " ".join(_tokenise(text))


def _longest_nonoverlapping_repeated_span(tokens: Sequence[str], min_gap: int = 1) -> int:
    """Longest repeated contiguous token span using binary search over n-grams.

    Repeats must be non-overlapping and separated by at least ``min_gap`` tokens.
    Runtime is O(n log n) expected for the trace lengths in this project.
    """
    n = len(tokens)
    if n < 2:
        return 0

    def exists(length: int) -> bool:
        if length <= 0:
            return True
        seen: dict[tuple[str, ...], int] = {}
        for start in range(0, n - length + 1):
            gram = tuple(tokens[start : start + length])
            prior = seen.get(gram)
            if prior is not None and start - prior >= length + min_gap:
                return True
            if prior is None:
                seen[gram] = start
        return False

    lo, hi = 0, n // 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exists(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo



def _longest_repeated_item_block(items: Sequence[str], min_gap: int = 0) -> int:
    n = len(items)
    if n < 2:
        return 0

    def exists(length: int) -> bool:
        if length <= 0:
            return True
        seen: dict[tuple[str, ...], int] = {}
        for start in range(n - length + 1):
            block = tuple(items[start : start + length])
            prior = seen.get(block)
            if prior is not None and start - prior >= length + min_gap:
                return True
            seen.setdefault(block, start)
        return False

    lo, hi = 0, n // 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exists(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _longest_suffix_copy_span(tokens: Sequence[str]) -> int:
    n = len(tokens)
    if n < 2:
        return 0

    def exists(length: int) -> bool:
        if length <= 0:
            return True
        suffix = tuple(tokens[n - length :])
        latest_start = n - 2 * length
        if latest_start < 0:
            return False
        for start in range(latest_start + 1):
            if tuple(tokens[start : start + length]) == suffix:
                return True
        return False

    lo, hi = 0, n // 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exists(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo

def _repeated_ngram_fraction(tokens: Sequence[str], n: int) -> tuple[float, int]:
    if len(tokens) < n or n <= 0:
        return 0.0, 0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = {gram for gram, count in counts.items() if count >= 2}
    covered = np.zeros(len(tokens), dtype=bool)
    occurrences = 0
    for i, gram in enumerate(grams):
        if gram in repeated:
            covered[i : i + n] = True
            occurrences += 1
    return float(covered.mean()), int(occurrences)


def _arrow_paths(text: object) -> list[list[str]]:
    paths: list[list[str]] = []
    for match in ARROW_PATH_RE.finditer(_normalise_text(text)):
        nodes = [piece.strip().lower() for piece in ARROW_RE.split(match.group("path"))]
        nodes = [node for node in nodes if node]
        if len(nodes) >= 2:
            paths.append(nodes)
    return paths


def _transition_metrics(paths: Sequence[Sequence[str]]) -> dict[str, float | int]:
    transitions: list[tuple[str, str]] = []
    for path in paths:
        transitions.extend(zip(path[:-1], path[1:]))
    counts = Counter(transitions)
    repeated_occurrences = sum(count - 1 for count in counts.values() if count > 1)
    repeated_types = sum(1 for count in counts.values() if count > 1)
    total = len(transitions)
    return {
        "arrow_path_count": int(len(paths)),
        "transition_count": int(total),
        "repeated_transition_occurrences": int(repeated_occurrences),
        "repeated_transition_types": int(repeated_types),
        "repeated_transition_fraction": float(repeated_occurrences / total) if total else 0.0,
    }


def _exact_sentence_recurrence(sentences: Sequence[str], min_gap: int) -> tuple[int, int | None, np.ndarray]:
    seen: dict[str, int] = {}
    repeated = 0
    onset: int | None = None
    flags = np.zeros(len(sentences), dtype=bool)
    for index, sentence in enumerate(sentences):
        normalised = _normalised_sentence(sentence)
        prior = seen.get(normalised)
        if prior is not None and index - prior >= min_gap:
            repeated += 1
            flags[index] = True
            if onset is None:
                onset = index
        else:
            seen.setdefault(normalised, index)
    return repeated, onset, flags


def _semantic_recurrence(
    sentences: Sequence[str],
    *,
    model,
    threshold: float,
    min_gap: int,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Return max prior similarities, threshold flags, and first recurrence index."""
    n = len(sentences)
    maxima = np.zeros(n, dtype=float)
    flags = np.zeros(n, dtype=bool)
    if model is None or n == 0:
        return maxima, flags, None
    embeddings = model.encode(
        list(sentences),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    onset: int | None = None
    for i in range(n):
        candidates = embeddings[: max(0, i - min_gap + 1)]
        if len(candidates) == 0:
            continue
        score = float(np.max(candidates @ embeddings[i]))
        maxima[i] = score
        if score >= threshold:
            flags[i] = True
            if onset is None:
                onset = i
    return maxima, flags, onset


def extract_repetition_metrics(
    reasoning: object,
    config: RepetitionConfig,
    *,
    semantic_model=None,
) -> tuple[dict[str, object], pd.DataFrame]:
    text = _normalise_text(reasoning)
    tokens = _tokenise(text)
    sentences = _sentences(text, config.min_sentence_tokens)
    exact_count, exact_onset, exact_flags = _exact_sentence_recurrence(
        sentences, config.min_sentence_gap
    )
    semantic_scores, semantic_flags, semantic_onset = _semantic_recurrence(
        sentences,
        model=semantic_model,
        threshold=config.semantic_threshold,
        min_gap=config.min_sentence_gap,
    )
    ngram_fraction, repeated_ngram_occurrences = _repeated_ngram_fraction(
        tokens, config.min_ngram
    )
    longest_span = _longest_nonoverlapping_repeated_span(tokens)
    normalised_sentences = [_normalised_sentence(sentence) for sentence in sentences]
    longest_sentence_block = _longest_repeated_item_block(normalised_sentences, min_gap=0)
    longest_suffix_span = _longest_suffix_copy_span(tokens)
    transition = _transition_metrics(_arrow_paths(text))

    broad_surface_recurrence = bool(
        exact_count > 0
        or longest_span >= config.min_repeated_span
        or transition["repeated_transition_occurrences"] >= 2
    )
    semantic_loop = bool(semantic_flags.any()) if config.semantic_enabled else False
    span_fraction = float(longest_span / max(len(tokens), 1))
    severe_surface_loop = bool(
        (
            longest_span >= config.severe_loop_min_span
            and span_fraction >= config.severe_loop_min_fraction
        )
        or longest_sentence_block >= config.severe_loop_min_sentence_block
        or longest_suffix_span >= config.severe_loop_min_suffix_span
    )
    # Primary loop definition is deliberately conservative. Semantic recurrence
    # alone is not sufficient because systematic search produces semantically
    # similar sentences without degeneration.
    loop_detected = severe_surface_loop
    loop_detected_lenient = bool(
        (longest_span >= 50 and span_fraction >= 0.05)
        or longest_sentence_block >= 5
        or longest_suffix_span >= 25
    )
    loop_detected_strict = bool(
        (longest_span >= 150 and span_fraction >= 0.12)
        or longest_sentence_block >= 20
        or longest_suffix_span >= 80
    )

    onset_candidates = [value for value in (exact_onset, semantic_onset) if value is not None]
    loop_onset = min(onset_candidates) if (loop_detected and onset_candidates) else None
    if loop_onset is None and severe_surface_loop and len(sentences):
        # Token/path repetition has no exact sentence index. Assign the first
        # sentence containing a transition already seen earlier when possible.
        prior_transitions: set[tuple[str, str]] = set()
        for i, sentence in enumerate(sentences):
            transitions = [edge for path in _arrow_paths(sentence) for edge in zip(path[:-1], path[1:])]
            if any(edge in prior_transitions for edge in transitions):
                loop_onset = i
                break
            prior_transitions.update(transitions)

    summary: dict[str, object] = {
        "reasoning_characters": int(len(text)),
        "reasoning_tokens": int(len(tokens)),
        "reasoning_sentences": int(len(sentences)),
        "exact_repeated_sentence_count": int(exact_count),
        "exact_sentence_repetition": bool(exact_count > 0),
        "repeated_ngram_fraction": float(ngram_fraction),
        "repeated_ngram_occurrences": int(repeated_ngram_occurrences),
        "longest_repeated_token_span": int(longest_span),
        "longest_repeated_token_span_fraction": span_fraction,
        "longest_repeated_sentence_block": int(longest_sentence_block),
        "longest_suffix_copy_span": int(longest_suffix_span),
        "broad_surface_recurrence": broad_surface_recurrence,
        "semantic_recurrence_count": int(semantic_flags.sum()),
        "max_semantic_recurrence": float(semantic_scores.max()) if len(semantic_scores) else 0.0,
        "mean_semantic_recurrence": float(semantic_scores.mean()) if len(semantic_scores) else 0.0,
        "surface_loop_detected": severe_surface_loop,
        "semantic_loop_detected": semantic_loop,
        "loop_detected": loop_detected,
        "loop_detected_lenient": loop_detected_lenient,
        "loop_detected_strict": loop_detected_strict,
        "loop_onset_sentence": int(loop_onset) if loop_onset is not None else np.nan,
        "loop_onset_fraction": (
            float(loop_onset / max(len(sentences) - 1, 1)) if loop_onset is not None else np.nan
        ),
        **transition,
    }

    step_rows: list[dict[str, object]] = []
    prior_transition_counts: Counter[tuple[str, str]] = Counter()
    for i, sentence in enumerate(sentences):
        transitions = [edge for path in _arrow_paths(sentence) for edge in zip(path[:-1], path[1:])]
        repeated_transition_here = sum(prior_transition_counts[edge] > 0 for edge in transitions)
        for edge in transitions:
            prior_transition_counts[edge] += 1
        event = bool(loop_onset is not None and i == loop_onset)
        step_rows.append({
            "sentence_index": i,
            "sentence_text": sentence,
            "sentence_tokens": len(_tokenise(sentence)),
            "exact_recurrence_here": bool(exact_flags[i]) if i < len(exact_flags) else False,
            "semantic_recurrence_score": float(semantic_scores[i]) if i < len(semantic_scores) else 0.0,
            "semantic_recurrence_here": bool(semantic_flags[i]) if i < len(semantic_flags) else False,
            "repeated_transition_count_here": int(repeated_transition_here),
            "loop_onset_event": event,
            "at_or_after_loop_onset": bool(loop_onset is not None and i >= loop_onset),
        })
    return summary, pd.DataFrame(step_rows)


def _column(frame: pd.DataFrame, *names: str) -> str | None:
    lower = {str(column).lower(): str(column) for column in frame.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _parse_bool(value: object) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "success", "correct"}:
        return 1.0
    if text in {"0", "false", "no", "failure", "incorrect"}:
        return 0.0
    return _safe_float(value)


def _infer_result_metadata(path: Path, root: Path) -> dict[str, object]:
    rel = path.relative_to(root)
    parts = rel.parts
    result: dict[str, object] = {"source_file": str(path)}
    if "CoTStrategy" in parts:
        idx = parts.index("CoTStrategy")
        if idx >= 1:
            result["model"] = parts[idx - 1]
        result["strategy"] = "CoTStrategy"
        if idx + 1 < len(parts):
            result["graph_naming"] = parts[idx + 1]
        if idx + 2 < len(parts):
            result["graph_description_order"] = parts[idx + 2]
    if "ids" in parts:
        idx = parts.index("ids")
        if idx + 1 < len(parts):
            result["task_desc_id"] = str(parts[idx + 1])
    for part in parts:
        lower = part.lower()
        if lower in {"json", "list", "plain", "csv", "compact"}:
            result.setdefault("output_format", lower)
    naming = str(result.get("graph_naming", ""))
    if naming == "names_naming":
        result["set"] = "people"
    elif naming == "random_naming":
        result["set"] = "numbers"
    else:
        result["set"] = naming or "unknown"
    return result


def _matching_path_analysis(result_file: Path) -> Path | None:
    name = result_file.name
    if not name.startswith("results"):
        return None
    candidate = result_file.with_name("path_analysis_" + name)
    if candidate.exists():
        return candidate
    suffix = name.removeprefix("results")
    candidate = result_file.with_name("path_analysis_results" + suffix)
    if candidate.exists():
        return candidate
    matches = sorted(result_file.parent.glob("path_analysis_results*.csv"))
    return matches[0] if len(matches) == 1 else None


def discover_trace_rows(
    results_root: Path,
    *,
    model: str,
    strategy: str,
    graph_namings: Sequence[str],
    graph_order: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    audit: list[dict[str, object]] = []
    files = sorted(results_root.rglob("results*.csv"))
    for path in files:
        if path.name.startswith("results_save") or "path_analysis" in path.name:
            continue
        metadata = _infer_result_metadata(path, results_root)
        if model and str(metadata.get("model", "")) != model:
            continue
        if strategy and str(metadata.get("strategy", "")) != strategy:
            continue
        if graph_namings and str(metadata.get("graph_naming", "")) not in set(graph_namings):
            continue
        if graph_order and str(metadata.get("graph_description_order", "")) != graph_order:
            continue
        try:
            frame = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            audit.append({"source_file": str(path), "status": f"read_error:{type(exc).__name__}", "rows": 0})
            continue
        reasoning_col = _column(frame, "reasoning", "cot", "chain_of_thought", "response")
        trial_col = _column(frame, "trialID", "TrialID", "trial_id", "graph_key")
        if reasoning_col is None or trial_col is None:
            audit.append({"source_file": str(path), "status": "missing_reasoning_or_trial", "rows": int(len(frame))})
            continue
        work = pd.DataFrame({
            "reasoning": frame[reasoning_col].map(_normalise_text),
            "trialID": frame[trial_col].astype(str),
            "source_row": np.arange(len(frame), dtype=int),
        })
        for key, value in metadata.items():
            work[key] = value
        if "analysis_condition" not in work:
            work["analysis_condition"] = (
                "task_desc=" + work.get("task_desc_id", pd.Series("unknown", index=work.index)).astype(str)
                + "|order=" + work.get("graph_description_order", pd.Series("unknown", index=work.index)).astype(str)
                + "|format=" + work.get("output_format", pd.Series("default", index=work.index)).astype(str)
            )
        finish_col = _column(frame, "finish_reason")
        if finish_col:
            work["finish_reason"] = frame[finish_col].astype(str)
        path_col = _column(frame, "path", "original_path")
        if path_col:
            work["generated_path"] = frame[path_col].astype(str)

        analysis_file = _matching_path_analysis(path)
        if analysis_file is not None:
            try:
                analysis = pd.read_csv(analysis_file, low_memory=False)
                analysis_trial = _column(analysis, "trialID", "TrialID", "trial_id")
                if analysis_trial:
                    selected = analysis.copy()
                    selected["trialID"] = selected[analysis_trial].astype(str)
                    keep_map = {
                        "task_completed_successfully": ("task_completed_successfully",),
                        "percentage_rewards": ("percentage_total_rewards_collected_in_valid_segment",),
                        "total_rewards": ("total_rewards_on_map_count",),
                        "grid_size": ("grid_size",),
                        "depth_id": ("depth_id",),
                        "invalid_path_format": ("invalid_path_format",),
                    }
                    keep = ["trialID"]
                    rename: dict[str, str] = {}
                    for target, aliases in keep_map.items():
                        source = _column(selected, *aliases)
                        if source:
                            keep.append(source)
                            rename[source] = target
                    selected = selected[keep].rename(columns=rename).drop_duplicates("trialID")
                    work = work.merge(selected, on="trialID", how="left", validate="many_to_one")
            except Exception as exc:
                audit.append({
                    "source_file": str(path),
                    "status": f"path_analysis_error:{type(exc).__name__}",
                    "rows": int(len(frame)),
                    "path_analysis_file": str(analysis_file),
                })
        work["trace_id"] = work.apply(
            lambda row: hashlib.sha1(
                f"{row['source_file']}::{row['source_row']}::{row['trialID']}".encode("utf-8")
            ).hexdigest()[:20],
            axis=1,
        )
        rows.append(work)
        audit.append({
            "source_file": str(path),
            "status": "ok",
            "rows": int(len(work)),
            "path_analysis_file": str(analysis_file) if analysis_file else "",
        })
    if not rows:
        raise FileNotFoundError(
            "No compatible trace result files were found. Check --results-root, --model, "
            "--strategy, --graph-namings, and --graph-order."
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(audit)


def load_trace_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    reasoning = _column(frame, "reasoning", "cot", "chain_of_thought", "response")
    trial = _column(frame, "trialID", "TrialID", "trial_id", "graph_key")
    if reasoning is None or trial is None:
        raise KeyError("Trace table must contain reasoning and trial/graph identifier columns.")
    work = frame.copy()
    work["reasoning"] = work[reasoning].map(_normalise_text)
    work["trialID"] = work[trial].astype(str)
    if "trace_id" not in work:
        work["trace_id"] = [hashlib.sha1(f"trace::{i}::{v}".encode()).hexdigest()[:20] for i, v in enumerate(work["trialID"])]
    if "graph_key" not in work:
        work["graph_key"] = work["trialID"]
    if "analysis_condition" not in work and "task_desc_id" in work:
        work["analysis_condition"] = (
            "task_desc=" + work["task_desc_id"].astype(str)
            + "|order=" + work.get("graph_description_order", pd.Series("unknown", index=work.index)).astype(str)
            + "|format=" + work.get("output_format", pd.Series("default", index=work.index)).astype(str)
        )
    if "set" not in work:
        naming = _column(work, "graph_naming")
        if naming:
            work["set"] = work[naming].map({"names_naming": "people", "random_naming": "numbers"}).fillna(work[naming].astype(str))
    return work


def _load_semantic_model(config: RepetitionConfig):
    if not config.semantic_enabled:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Semantic recurrence requested but sentence-transformers is unavailable. "
            "Install it or rerun with --no-semantic."
        ) from exc
    return SentenceTransformer(config.semantic_model)


def _extract_trace_payload(payload: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]]]:
    config = RepetitionConfig(**payload["config"])
    summary, steps = extract_repetition_metrics(payload["reasoning"], config, semantic_model=None)
    summary["trace_id"] = payload["trace_id"]
    step_rows = steps.assign(trace_id=payload["trace_id"]).to_dict(orient="records")
    return summary, step_rows


def extract_all_repetition_metrics(
    traces: pd.DataFrame,
    config: RepetitionConfig,
    *,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    semantic_model = _load_semantic_model(config)
    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []

    # SentenceTransformer objects are not reliably process-safe. Semantic mode
    # runs serially; lexical/state extraction parallelises across traces.
    if semantic_model is not None:
        for row in traces[["trace_id", "reasoning"]].itertuples(index=False):
            summary, steps = extract_repetition_metrics(
                row.reasoning, config, semantic_model=semantic_model
            )
            summary["trace_id"] = row.trace_id
            summaries.append(summary)
            if not steps.empty:
                steps["trace_id"] = row.trace_id
                step_rows.extend(steps.to_dict(orient="records"))
    else:
        payloads = [
            {
                "trace_id": str(row.trace_id),
                "reasoning": row.reasoning,
                "config": config.__dict__,
            }
            for row in traces[["trace_id", "reasoning"]].itertuples(index=False)
        ]
        workers = (os.cpu_count() or 1) if jobs == -1 else max(1, int(jobs))
        workers = min(workers, max(1, len(payloads)))
        if workers == 1:
            results = [_extract_trace_payload(payload) for payload in payloads]
        else:
            results = []
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_extract_trace_payload, payload) for payload in payloads]
                for future in as_completed(futures):
                    results.append(future.result())
        for summary, steps in results:
            summaries.append(summary)
            step_rows.extend(steps)
    return pd.DataFrame(summaries), pd.DataFrame(step_rows)


def _standardise_trace_columns(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if "graph_key" not in data:
        data["graph_key"] = data["trialID"].astype(str)
    data["graph_key"] = data["graph_key"].astype(str)
    if "set" in data:
        data["set"] = data["set"].astype(str)
    if "task_completed_successfully" in data:
        data["trace_correct"] = data["task_completed_successfully"].map(_parse_bool)
    elif "trace_correct" in data:
        data["trace_correct"] = data["trace_correct"].map(_parse_bool)
    if "total_rewards" in data:
        data["total_rewards"] = pd.to_numeric(data["total_rewards"], errors="coerce")
    if "task_desc_id" in data:
        data["task_desc_id"] = data["task_desc_id"].astype(str)
    if "grid_size" in data:
        parsed = data["grid_size"].astype(str).str.extract(r"X(?P<x>\d+)Y(?P<y>\d+)")
        data["grid_nodes"] = pd.to_numeric(parsed["x"], errors="coerce") * pd.to_numeric(parsed["y"], errors="coerce")
    elif "grid_nodes" not in data:
        identifier = data["trialID"] if "trialID" in data else data["graph_key"]
        parsed = identifier.astype(str).str.extract(r"X(?P<x>\d+)Y(?P<y>\d+)")
        data["grid_nodes"] = pd.to_numeric(parsed["x"], errors="coerce") * pd.to_numeric(parsed["y"], errors="coerce")
    return data



def restrict_to_paired_traces(traces: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = traces.copy()
    key_candidates = [
        ("graph_key", "analysis_condition"),
        ("graph_key", "task_desc_id", "graph_description_order"),
        ("graph_key", "task_desc_id"),
        ("graph_key",),
    ]
    keys = next((candidate for candidate in key_candidates if all(column in data for column in candidate)), None)
    if keys is None or "set" not in data:
        raise KeyError("Cannot construct paired trace keys; graph_key and set are required.")
    sort_columns = [*keys, "set"]
    for optional in ("source_file", "source_row", "trace_id"):
        if optional in data:
            sort_columns.append(optional)
    data = data.sort_values(sort_columns).copy()
    data["pair_replicate"] = data.groupby([*keys, "set"], dropna=False).cumcount()
    pair_columns = [*keys, "pair_replicate"]
    set_counts = data.groupby(pair_columns, dropna=False)["set"].nunique()
    valid_index = set_counts[set_counts.eq(2)].index
    marker = data.set_index(pair_columns).index.isin(valid_index)
    retained = data.loc[marker].copy()
    retained["paired_trace_key"] = retained[pair_columns].astype(str).agg("||".join, axis=1)
    duplicate_cells = data.groupby([*pair_columns, "set"], dropna=False).size()
    audit = pd.DataFrame([
        {
            "pair_key_columns": "+".join(keys),
            "input_traces": int(len(data)),
            "retained_traces": int(len(retained)),
            "retained_pairs": int(retained["paired_trace_key"].nunique()),
            "unpaired_traces_removed": int(len(data) - len(retained)),
            "duplicate_pair_set_cells": int((duplicate_cells > 1).sum()),
            "people_retained": int(retained["set"].eq("people").sum()),
            "numbers_retained": int(retained["set"].eq("numbers").sum()),
        }
    ])
    if retained.empty:
        raise ValueError("No matched people/numbers trace pairs remained after restriction.")
    return retained.reset_index(drop=True), audit

def _standardise_decision_columns(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if "graph_key" not in data:
        trial = _column(data, "trialID", "TrialID", "trial_id")
        if trial:
            data["graph_key"] = data[trial].astype(str)
    if "graph_key" in data:
        data["graph_key"] = data["graph_key"].astype(str)
    if "task_desc_id" in data:
        data["task_desc_id"] = data["task_desc_id"].astype(str)
    if "set" in data:
        data["set"] = data["set"].astype(str)
    if "z_shift_x_generic_spread" not in data and {"z_centroid_shift", "z_generic_spread"}.issubset(data.columns):
        data["z_shift_x_generic_spread"] = (
            pd.to_numeric(data["z_centroid_shift"], errors="coerce")
            * pd.to_numeric(data["z_generic_spread"], errors="coerce")
        )
    return data


def _candidate_join_specs(traces: pd.DataFrame, decisions: pd.DataFrame) -> list[JoinSpec]:
    proposals = [
        ("set", "graph_key", "analysis_condition"),
        ("set", "graph_key", "task_desc_id", "graph_description_order", "output_format"),
        ("set", "graph_key", "task_desc_id", "graph_description_order"),
        ("set", "graph_key", "task_desc_id"),
        ("set", "graph_key"),
    ]
    result: list[JoinSpec] = []
    for columns in proposals:
        if all(column in traces.columns and column in decisions.columns for column in columns):
            result.append(JoinSpec(tuple(columns), tuple(columns), "+".join(columns)))
    return result


def choose_join_spec(traces: pd.DataFrame, decisions: pd.DataFrame) -> tuple[JoinSpec, pd.DataFrame]:
    audits: list[dict[str, object]] = []
    specs = _candidate_join_specs(traces, decisions)
    if not specs:
        raise KeyError(
            "No compatible trace-to-decision join keys. Ensure both tables contain set and graph_key, "
            "preferably task_desc_id or analysis_condition."
        )
    best: tuple[float, JoinSpec] | None = None
    for spec in specs:
        trace_keys = traces[list(spec.trace_columns)].drop_duplicates()
        decision_keys = decisions[list(spec.decision_columns)].drop_duplicates()
        merged = trace_keys.merge(
            decision_keys,
            left_on=list(spec.trace_columns),
            right_on=list(spec.decision_columns),
            how="left",
            indicator=True,
        )
        coverage = float(merged["_merge"].eq("both").mean()) if len(merged) else 0.0
        # Ambiguity is the number of distinct trace rows sharing one proposed key.
        trace_mult = traces.groupby(list(spec.trace_columns), dropna=False)["trace_id"].nunique()
        ambiguous = int((trace_mult > 1).sum())
        max_mult = int(trace_mult.max()) if len(trace_mult) else 0
        score = coverage - 0.05 * (ambiguous > 0) - 0.001 * ambiguous
        audits.append({
            "join_spec": spec.label,
            "coverage": coverage,
            "ambiguous_trace_keys": ambiguous,
            "max_traces_per_key": max_mult,
            "score": score,
        })
        if best is None or score > best[0]:
            best = (score, spec)
    assert best is not None
    selected = best[1]
    return selected, pd.DataFrame(audits)


def aggregate_representation_to_traces(
    traces: pd.DataFrame,
    decisions: pd.DataFrame,
    spec: JoinSpec,
    *,
    early_decisions: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    representation = [FOCAL, *itertools.chain.from_iterable(BLOCKS.values())]
    representation = list(dict.fromkeys(column for column in representation if column in decisions.columns))
    if FOCAL not in representation:
        raise KeyError(f"Decision table is missing required focal variable {FOCAL}.")
    work = decisions.copy()
    if "decision_index" in work:
        work["_decision_index"] = pd.to_numeric(work["decision_index"], errors="coerce")
    elif "z_decision_index" in work:
        # z_decision_index is only usable for ordering when no raw index exists.
        work["_decision_index"] = pd.to_numeric(work["z_decision_index"], errors="coerce")
    else:
        work["_decision_index"] = work.groupby(list(spec.decision_columns)).cumcount()

    group_cols = list(spec.decision_columns)
    grouped_rows: list[dict[str, object]] = []
    for key, group in work.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = {column: value for column, value in zip(group_cols, key)}
        group = group.sort_values("_decision_index")
        row["representation_decisions"] = int(len(group))
        item_col = "item_key" if "item_key" in group else ("item" if "item" in group else None)
        row["representation_items"] = int(group[item_col].nunique()) if item_col else np.nan
        early = group.head(max(1, int(early_decisions)))
        for column in representation:
            values = pd.to_numeric(group[column], errors="coerce")
            early_values = pd.to_numeric(early[column], errors="coerce")
            row[f"trace_mean__{column}"] = float(values.mean())
            row[f"trace_max__{column}"] = float(values.max())
            row[f"trace_sd__{column}"] = float(values.std(ddof=0))
            row[f"trace_early_mean__{column}"] = float(early_values.mean())
        grouped_rows.append(row)
    aggregated = pd.DataFrame(grouped_rows)
    result = traces.merge(
        aggregated,
        left_on=list(spec.trace_columns),
        right_on=list(spec.decision_columns),
        how="left",
        validate="many_to_one" if not traces.duplicated(list(spec.trace_columns)).any() else "many_to_many",
        suffixes=("", "__decision"),
    )
    audit = pd.DataFrame({
        "trace_id": result["trace_id"],
        "representation_matched": result[f"trace_mean__{FOCAL}"].notna(),
    })
    return result, audit


def _zscore(frame: pd.DataFrame, source: str, target: str) -> None:
    values = pd.to_numeric(frame[source], errors="coerce")
    sd = float(values.std(ddof=0))
    frame[target] = (values - float(values.mean())) / sd if np.isfinite(sd) and sd > 1e-12 else np.nan


def materialise_trace_analysis_columns(frame: pd.DataFrame, aggregation: str) -> pd.DataFrame:
    data = _standardise_trace_columns(frame)
    data["is_people"] = data["set"].eq("people").astype(float)
    for outcome in ("loop_detected", "loop_detected_lenient", "loop_detected_strict"):
        if outcome in data:
            data[outcome] = data[outcome].astype(float)
            if "reasoning_tokens" in data:
                data.loc[pd.to_numeric(data["reasoning_tokens"], errors="coerce") < 20, outcome] = np.nan
    for source, target in (
        ("reasoning_tokens", "z_reasoning_tokens"),
        ("total_rewards", "z_total_rewards"),
        ("grid_nodes", "z_grid_nodes"),
    ):
        if source in data:
            _zscore(data, source, target)
    prefix = {
        "mean": "trace_mean__",
        "max": "trace_max__",
        "early_mean": "trace_early_mean__",
    }[aggregation]
    required_repr = [FOCAL, *itertools.chain.from_iterable(BLOCKS.values())]
    for column in dict.fromkeys(required_repr):
        source = prefix + column
        if source in data:
            # Decision-level features are already z-scored. Aggregation changes
            # their scale, so re-standardise at the trace level for comparable betas.
            _zscore(data, source, "trace_" + column)
    if {"trace_z_centroid_shift", "trace_z_generic_spread"}.issubset(data.columns):
        data["trace_z_shift_x_generic_spread"] = (
            data["trace_z_centroid_shift"] * data["trace_z_generic_spread"]
        )
    data["trace_z_task_context_spread_x_people"] = (
        data.get("trace_z_task_context_spread", np.nan) * data["is_people"]
    )
    return data


def _present_controls(data: pd.DataFrame) -> list[str]:
    result: list[str] = []
    for column in DEFAULT_TRACE_CONTROLS:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        if values.notna().mean() >= 0.7 and values.nunique(dropna=True) >= 2:
            result.append(column)
    return result


def _trace_feature(column: str) -> str:
    return "trace_" + column


def _fit_binomial_glmm(
    data: pd.DataFrame,
    *,
    outcome: str,
    terms: Sequence[str],
    model_id: str,
    subset: str = "pooled",
    random_effects: Sequence[str] = ("graph_key", "analysis_condition"),
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    available_terms = [term for term in terms if term in data.columns]
    categorical_terms = [term for term in available_terms if term.startswith("C(")]
    raw_required = [outcome]
    raw_required.extend(term[2:-1] if term.startswith("C(") else term for term in available_terms)
    usable_re = [column for column in random_effects if column in data and data[column].nunique() >= 2]
    raw_required.extend(usable_re)
    work = data.dropna(subset=list(dict.fromkeys(raw_required))).copy()
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")
    work = work[work[outcome].isin([0, 1])]
    formula = f"{outcome} ~ " + (" + ".join(available_terms) if available_terms else "1")
    summary: dict[str, object] = {
        "model_id": model_id,
        "subset": subset,
        "outcome": outcome,
        "formula": formula,
        "n_rows": int(len(work)),
        "event_rate": float(work[outcome].mean()) if len(work) else np.nan,
    }
    if len(work) < 30 or work[outcome].nunique() < 2:
        summary["status"] = "insufficient_data"
        return summary, [], []
    vc = {column: f"0 + C({column})" for column in usable_re}
    try:
        if vc:
            model = BinomialBayesMixedGLM.from_formula(formula, vc, work, vcp_p=1, fe_p=2)
            result = model.fit_vb()
            names = model.exog_names
            estimates = result.fe_mean
            sds = result.fe_sd
            variance_rows = [{
                "model_id": model_id,
                "random_effect": name,
                "posterior_log_sd_mean": float(mean),
                "posterior_log_sd_sd": float(sd),
                "random_intercept_sd": _safe_exp(float(mean)),
            } for name, mean, sd in zip(model.vcp_names, result.vcp_mean, result.vcp_sd)]
            optim = getattr(result, "optim_retvals", {}) or {}
            summary["status"] = "ok" if bool(optim.get("success", True)) else "optimisation_warning"
            summary["optim_message"] = str(optim.get("message", ""))
        else:
            result = smf.glm(formula, data=work, family=sm.families.Binomial()).fit()
            names = result.params.index.tolist()
            estimates = result.params.to_numpy()
            sds = result.bse.to_numpy()
            variance_rows = []
            summary["status"] = "ok"
    except Exception as exc:
        summary["status"] = f"fit_error:{type(exc).__name__}"
        summary["error"] = str(exc)
        return summary, [], []
    fixed_rows: list[dict[str, object]] = []
    for term, estimate, sd in zip(names, estimates, sds):
        estimate, sd = float(estimate), float(sd)
        z = estimate / sd if sd > 0 else np.nan
        fixed_rows.append({
            "model_id": model_id,
            "subset": subset,
            "outcome": outcome,
            "term": term,
            "posterior_mean": estimate,
            "posterior_sd": sd,
            "credible_95_low": estimate - 1.96 * sd,
            "credible_95_high": estimate + 1.96 * sd,
            "odds_ratio": _safe_exp(estimate),
            "odds_ratio_95_low": _safe_exp(estimate - 1.96 * sd),
            "odds_ratio_95_high": _safe_exp(estimate + 1.96 * sd),
            "p_normal_approx": _normal_p(z),
        })
    summary.update({
        "n_graphs": int(work["graph_key"].nunique()) if "graph_key" in work else np.nan,
        "n_conditions": int(work["analysis_condition"].nunique()) if "analysis_condition" in work else np.nan,
    })
    return summary, fixed_rows, variance_rows


def _decomposition_terms(blocks: Iterable[str]) -> list[str]:
    terms = ["trace_z_task_context_spread"]
    for block in blocks:
        terms.extend(_trace_feature(column) for column in BLOCKS[block])
    return list(dict.fromkeys(terms))


def run_observational_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    controls = _present_controls(data)
    specs: list[tuple[str, str, str, list[str]]] = [
        ("loop::people_only", "pooled", "loop_detected", ["is_people", *controls]),
        ("loop::task_spread", "pooled", "loop_detected", ["is_people", "trace_z_task_context_spread", *controls]),
        (
            "loop::task_spread_length_adjusted_sensitivity",
            "pooled",
            "loop_detected",
            ["is_people", "trace_z_task_context_spread", "z_reasoning_tokens", *controls],
        ),
        (
            "loop::task_spread_set_interaction",
            "pooled",
            "loop_detected",
            [
                "is_people",
                "trace_z_task_context_spread",
                "trace_z_task_context_spread_x_people",
                *controls,
            ],
        ),
        ("loop::task_spread::people", "people", "loop_detected", ["trace_z_task_context_spread", *controls]),
        ("loop::task_spread::numbers", "numbers", "loop_detected", ["trace_z_task_context_spread", *controls]),
        ("loop_lenient::task_spread", "pooled", "loop_detected_lenient", ["is_people", "trace_z_task_context_spread", *controls]),
        ("loop_strict::task_spread", "pooled", "loop_detected_strict", ["is_people", "trace_z_task_context_spread", *controls]),
    ]
    block_names = tuple(BLOCKS)
    for subset in ("pooled", "people", "numbers"):
        for size in range(len(block_names) + 1):
            for combo in itertools.combinations(block_names, size):
                label = "+".join(combo) if combo else "none"
                set_term = ["is_people"] if subset == "pooled" else []
                specs.append((
                    f"loop_decomposition::{subset}::{label}",
                    subset,
                    "loop_detected",
                    [*set_term, *_decomposition_terms(combo), *controls],
                ))
    if "trace_correct" in data and data["trace_correct"].notna().any():
        specs.extend([
            ("accuracy::people_only", "pooled", "trace_correct", ["is_people", *controls]),
            ("accuracy::add_loop", "pooled", "trace_correct", ["is_people", "loop_detected", *controls]),
            (
                "accuracy::spread_and_loop",
                "pooled",
                "trace_correct",
                ["is_people", "trace_z_task_context_spread", "loop_detected", *controls],
            ),
        ])
    summaries: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []
    variance: list[dict[str, object]] = []
    for model_id, subset, outcome, terms in specs:
        work = data if subset == "pooled" else data[data["set"].eq(subset)].copy()
        summary, f_rows, v_rows = _fit_binomial_glmm(
            work,
            outcome=outcome,
            terms=terms,
            model_id=model_id,
            subset=subset,
        )
        summaries.append(summary)
        fixed.extend(f_rows)
        variance.extend(v_rows)
    return pd.DataFrame(summaries), pd.DataFrame(fixed), pd.DataFrame(variance)

def shapley_suppression(fixed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    focal = fixed[
        fixed["model_id"].astype(str).str.startswith("loop_decomposition::")
        & fixed["term"].eq("trace_z_task_context_spread")
    ].copy()
    if focal.empty:
        return pd.DataFrame(), pd.DataFrame()
    parsed = focal["model_id"].str.split("::", expand=True)
    focal["subset"] = parsed[1]
    focal["blocks"] = parsed[2].replace("none", "")
    focal["block_set"] = focal["blocks"].map(lambda text: frozenset(filter(None, str(text).split("+"))))
    all_blocks = tuple(BLOCKS)
    rows: list[dict[str, object]] = []
    for subset, group in focal.groupby("subset"):
        values = {row.block_set: float(row.posterior_mean) for row in group.itertuples()}
        empty, full = frozenset(), frozenset(all_blocks)
        if empty not in values or full not in values:
            continue
        total = values[full] - values[empty]
        for block in all_blocks:
            contribution = 0.0
            marginals: list[float] = []
            others = [candidate for candidate in all_blocks if candidate != block]
            for size in range(len(others) + 1):
                for combo in itertools.combinations(others, size):
                    base = frozenset(combo)
                    with_block = base | {block}
                    if base not in values or with_block not in values:
                        continue
                    weight = math.factorial(size) * math.factorial(len(all_blocks) - size - 1) / math.factorial(len(all_blocks))
                    marginal = values[with_block] - values[base]
                    contribution += weight * marginal
                    marginals.append(marginal)
            rows.append({
                "subset": subset,
                "block": block,
                "shapley_beta_change": contribution,
                "total_beta_change": total,
                "fraction_of_total_change": contribution / total if abs(total) > 1e-12 else np.nan,
                "mean_marginal_change": float(np.mean(marginals)) if marginals else np.nan,
                "min_marginal_change": float(np.min(marginals)) if marginals else np.nan,
                "max_marginal_change": float(np.max(marginals)) if marginals else np.nan,
            })
    return focal.drop(columns="block_set"), pd.DataFrame(rows)

def fit_count_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    outcomes = [
        "exact_repeated_sentence_count",
        "repeated_transition_occurrences",
        "semantic_recurrence_count",
    ]
    controls = _present_controls(data)
    rows: list[dict[str, object]] = []
    coef_rows: list[dict[str, object]] = []
    for outcome in outcomes:
        if outcome not in data or pd.to_numeric(data[outcome], errors="coerce").sum() <= 0:
            continue
        terms = ["is_people", "trace_z_task_context_spread", *controls]
        work = data.dropna(subset=[outcome, *terms]).copy()
        work[outcome] = pd.to_numeric(work[outcome], errors="coerce")
        if len(work) < 30:
            continue
        formula = f"{outcome} ~ " + " + ".join(terms)
        try:
            model = smf.gee(
                formula,
                groups=work["graph_key"] if "graph_key" in work else work["trace_id"],
                data=work,
                family=sm.families.NegativeBinomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
                offset=np.log(np.maximum(pd.to_numeric(work["reasoning_tokens"], errors="coerce"), 1)),
            )
            result = model.fit()
            rows.append({
                "outcome": outcome,
                "status": "ok",
                "n_rows": int(len(work)),
                "formula": formula,
                "offset": "log(reasoning_tokens)",
            })
            for term, estimate, sd, pvalue in zip(result.params.index, result.params, result.bse, result.pvalues):
                coef_rows.append({
                    "outcome": outcome,
                    "term": term,
                    "estimate": float(estimate),
                    "robust_se": float(sd),
                    "rate_ratio": _safe_exp(float(estimate)),
                    "ci95_low": float(estimate - 1.96 * sd),
                    "ci95_high": float(estimate + 1.96 * sd),
                    "p_value": float(pvalue),
                })
        except Exception as exc:
            rows.append({"outcome": outcome, "status": f"fit_error:{type(exc).__name__}", "error": str(exc)})
    return pd.DataFrame(rows), pd.DataFrame(coef_rows)


def fit_onset_hazard(steps: pd.DataFrame, traces: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if steps.empty:
        return pd.DataFrame(), pd.DataFrame()
    trace_cols = [
        column for column in (
            "trace_id", "set", "is_people", "trace_z_task_context_spread",
            "graph_key", "analysis_condition",
        ) if column in traces
    ]
    data = steps.merge(traces[trace_cols].drop_duplicates("trace_id"), on="trace_id", how="left")
    # Risk set ends at the first onset event. Traces without onset contribute all sentences.
    first = data.loc[data["loop_onset_event"].astype(bool)].groupby("trace_id")["sentence_index"].min()
    data["first_onset"] = data["trace_id"].map(first)
    data = data[data["first_onset"].isna() | (data["sentence_index"] <= data["first_onset"])].copy()
    data["time_fraction"] = data.groupby("trace_id")["sentence_index"].transform(
        lambda values: values / max(float(values.max()), 1.0)
    )
    data["lag_semantic_recurrence"] = data.groupby("trace_id")["semantic_recurrence_score"].shift(1).fillna(0.0)
    data["lag_repeated_transition"] = data.groupby("trace_id")["repeated_transition_count_here"].shift(1).fillna(0.0)
    terms = [
        "time_fraction",
        "is_people",
        "trace_z_task_context_spread",
        "lag_semantic_recurrence",
        "lag_repeated_transition",
    ]
    terms = [
        term for term in terms
        if term in data and pd.to_numeric(data[term], errors="coerce").nunique(dropna=True) >= 2
    ]
    outcome = "loop_onset_event"
    work = data.dropna(subset=[outcome, *terms]).copy()
    work[outcome] = work[outcome].astype(int)
    summary: list[dict[str, object]] = []
    coef: list[dict[str, object]] = []
    if len(work) < 50 or work[outcome].sum() < 5:
        return pd.DataFrame([{
            "status": "insufficient_events",
            "n_rows": int(len(work)),
            "events": int(work[outcome].sum()),
        }]), pd.DataFrame()
    formula = f"{outcome} ~ " + " + ".join(terms)
    try:
        result = smf.gee(
            formula,
            groups=work["trace_id"],
            data=work,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        unstable = bool(
            np.any(~np.isfinite(result.bse.to_numpy(dtype=float)))
            or np.any(np.abs(result.params.to_numpy(dtype=float)) > 20)
        )
        summary.append({
            "status": "unstable_separation" if unstable else "ok",
            "n_rows": int(len(work)),
            "traces": int(work["trace_id"].nunique()),
            "events": int(work[outcome].sum()),
            "formula": formula,
        })
        for term, estimate, sd, pvalue in zip(result.params.index, result.params, result.bse, result.pvalues):
            coef.append({
                "term": term,
                "estimate": float(estimate),
                "robust_se": float(sd),
                "odds_ratio": _safe_exp(float(estimate)),
                "ci95_low": float(estimate - 1.96 * sd),
                "ci95_high": float(estimate + 1.96 * sd),
                "p_value": float(pvalue),
            })
    except Exception as exc:
        summary.append({"status": f"fit_error:{type(exc).__name__}", "error": str(exc)})
    return pd.DataFrame(summary), pd.DataFrame(coef)


def _bootstrap_paired_difference(
    data: pd.DataFrame,
    *,
    branch_a: str,
    branch_b: str,
    outcome: str,
    source_col: str,
    branch_col: str,
    repetitions: int,
    seed: int,
) -> dict[str, object]:
    pivot = data.pivot_table(index=source_col, columns=branch_col, values=outcome, aggfunc="mean")
    if branch_a not in pivot or branch_b not in pivot:
        return {"status": "missing_branch"}
    pair = pivot[[branch_a, branch_b]].dropna()
    if pair.empty:
        return {"status": "no_matched_sources"}
    diff = (pair[branch_a] - pair[branch_b]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        sample = rng.integers(0, len(diff), size=len(diff))
        boot[i] = float(diff[sample].mean())
    return {
        "status": "ok",
        "matched_sources": int(len(diff)),
        "mean_difference": float(diff.mean()),
        "median_source_difference": float(np.median(diff)),
        "bootstrap_95_low": float(np.quantile(boot, 0.025)),
        "bootstrap_95_high": float(np.quantile(boot, 0.975)),
        "fraction_bootstrap_positive": float((boot > 0).mean()),
        "fraction_bootstrap_negative": float((boot < 0).mean()),
    }


def run_intervention_analysis(
    intervention_path: Path,
    config: RepetitionConfig,
    *,
    jobs: int,
    bootstrap_repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if intervention_path.is_dir():
        parts: list[pd.DataFrame] = []
        for csv_path in sorted(intervention_path.rglob("*.csv")):
            try:
                part = pd.read_csv(csv_path, low_memory=False)
            except Exception:
                continue
            part["_intervention_source_file"] = str(csv_path)
            parts.append(part)
        if not parts:
            raise FileNotFoundError(f"No readable CSV files under {intervention_path}")
        raw = pd.concat(parts, ignore_index=True, sort=False)
    else:
        raw = pd.read_csv(intervention_path, low_memory=False)
    reasoning_col = _column(
        raw, "reasoning", "continuation", "continuation_text", "full_reasoning",
        "full_response", "assistant_output", "generated_text", "response"
    )
    branch_col = _column(
        raw, "branch", "branch_name", "condition", "intervention",
        "intervention_type", "treatment"
    )
    source_col = _column(
        raw, "source_trace_id", "source_trace_key", "source_id", "parent_id",
        "source_run_id", "source_run_key", "source_run"
    )
    if reasoning_col is None or branch_col is None or source_col is None:
        raise KeyError(
            "Intervention CSV must contain reasoning/continuation, branch/condition, and source/parent identifier columns."
        )
    traces = pd.DataFrame({
        "trace_id": [hashlib.sha1(f"intervention::{i}".encode()).hexdigest()[:20] for i in range(len(raw))],
        "reasoning": raw[reasoning_col].map(_normalise_text),
        "branch": raw[branch_col].astype(str),
        "source_trace_id": raw[source_col].astype(str),
    })
    set_col = _column(raw, "set", "semantic_set")
    if set_col:
        traces["set"] = raw[set_col].astype(str)
    naming_col = _column(raw, "graph_naming")
    if "set" not in traces and naming_col:
        traces["set"] = raw[naming_col].map({"names_naming": "people", "random_naming": "numbers"}).fillna(raw[naming_col].astype(str))
    outcome_col = _column(
        raw, "task_completed_successfully", "correct", "success",
        "planning_correct", "decision_correct", "task_success"
    )
    if outcome_col:
        traces["trace_correct"] = raw[outcome_col].map(_parse_bool)
    metrics, steps = extract_all_repetition_metrics(traces, config, jobs=jobs)
    data = traces.merge(metrics, on="trace_id", how="left", validate="one_to_one")
    outcomes = [
        "loop_detected",
        "exact_repeated_sentence_count",
        "repeated_transition_occurrences",
        "repeated_ngram_fraction",
        "longest_repeated_token_span",
    ]
    if "trace_correct" in data:
        outcomes.append("trace_correct")
    contrasts: list[dict[str, object]] = []
    for branch_a, branch_b in DEFAULT_INTERVENTION_CONTRASTS:
        for outcome in outcomes:
            result = _bootstrap_paired_difference(
                data,
                branch_a=branch_a,
                branch_b=branch_b,
                outcome=outcome,
                source_col="source_trace_id",
                branch_col="branch",
                repetitions=bootstrap_repetitions,
                seed=_stable_hash(f"{branch_a}::{branch_b}::{outcome}", seed) % (2**32 - 1),
            )
            contrasts.append({
                "branch_a": branch_a,
                "branch_b": branch_b,
                "outcome": outcome,
                **result,
            })
    summary = data.groupby([column for column in ("set", "branch") if column in data], dropna=False).agg(
        traces=("trace_id", "size"),
        loop_rate=("loop_detected", "mean"),
        mean_exact_repeated_sentences=("exact_repeated_sentence_count", "mean"),
        mean_repeated_transitions=("repeated_transition_occurrences", "mean"),
        mean_repeated_ngram_fraction=("repeated_ngram_fraction", "mean"),
    ).reset_index()
    return data, steps, summary, pd.DataFrame(contrasts)



def _restriction_audit(traces: pd.DataFrame, decisions: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, object]] = []
    failures: list[str] = []

    def check_values(frame: pd.DataFrame, column: str, expected: set[str], label: str) -> None:
        if column not in frame:
            rows.append({"table": label, "check": column, "passed": False, "observed": "missing"})
            failures.append(f"{label} is missing {column}")
            return
        observed = set(frame[column].dropna().astype(str).unique())
        passed = observed == expected
        rows.append({"table": label, "check": column, "passed": passed, "observed": "|".join(sorted(observed))})
        if not passed:
            failures.append(f"{label} {column}: expected {sorted(expected)}, observed {sorted(observed)}")

    check_values(traces, "set", {"people", "numbers"}, "traces")
    check_values(decisions, "set", {"people", "numbers"}, "decisions")
    if "graph_description_order" in traces:
        check_values(traces, "graph_description_order", {"sorted_nodes_sorted_edges"}, "traces")
    if "graph_description_order" in decisions:
        check_values(decisions, "graph_description_order", {"sorted_nodes_sorted_edges"}, "decisions")

    for label, frame in (("traces", traces), ("decisions", decisions)):
        if {"set", "graph_naming"}.issubset(frame.columns):
            people = set(frame.loc[frame["set"].eq("people"), "graph_naming"].dropna().astype(str).unique())
            numbers = set(frame.loc[frame["set"].eq("numbers"), "graph_naming"].dropna().astype(str).unique())
            ok_people = people == {"names_naming"}
            ok_numbers = numbers == {"random_naming"}
            rows.append({"table": label, "check": "people_graph_naming", "passed": ok_people, "observed": "|".join(sorted(people))})
            rows.append({"table": label, "check": "numbers_graph_naming", "passed": ok_numbers, "observed": "|".join(sorted(numbers))})
            if not ok_people:
                failures.append(f"{label} people naming mismatch: {sorted(people)}")
            if not ok_numbers:
                failures.append(f"{label} numbers naming mismatch: {sorted(numbers)}")
    return pd.DataFrame(rows), failures


def process_accounting_summary(fixed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    models = ["accuracy::people_only", "accuracy::add_loop", "accuracy::spread_and_loop"]
    betas: dict[str, float] = {}
    for model in models:
        selected = fixed[(fixed["model_id"].eq(model)) & fixed["term"].eq("is_people")]
        if selected.empty:
            continue
        row = selected.iloc[0]
        beta = float(row["posterior_mean"])
        betas[model] = beta
        rows.append({
            "model_id": model,
            "people_beta": beta,
            "credible_95_low": float(row["credible_95_low"]),
            "credible_95_high": float(row["credible_95_high"]),
        })
    if not rows:
        return pd.DataFrame()
    baseline = betas.get("accuracy::people_only", np.nan)
    for row in rows:
        row["change_from_people_only"] = row["people_beta"] - baseline if np.isfinite(baseline) else np.nan
        row["absolute_magnitude_reduction"] = abs(baseline) - abs(row["people_beta"]) if np.isfinite(baseline) else np.nan
    loop = fixed[(fixed["model_id"].eq("accuracy::add_loop")) & fixed["term"].eq("loop_detected")]
    loop_beta = float(loop.iloc[0]["posterior_mean"]) if not loop.empty else np.nan
    for row in rows:
        row["loop_beta_in_add_loop_model"] = loop_beta
        row["interpretation"] = "post-treatment process accounting; not causal mediation"
    return pd.DataFrame(rows)

def _input_audit(traces: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in ("set", "graph_naming", "graph_description_order", "model", "strategy"):
        if column in traces:
            values = sorted(traces[column].dropna().astype(str).unique().tolist())
            rows.append({"check": column, "observed": "|".join(values), "n_unique": len(values)})
    rows.extend([
        {"check": "traces", "observed": int(len(traces)), "n_unique": int(traces["trace_id"].nunique())},
        {"check": "graphs", "observed": int(traces["graph_key"].nunique()) if "graph_key" in traces else np.nan, "n_unique": np.nan},
        {"check": "reasoning_nonempty_fraction", "observed": float(traces["reasoning"].str.len().gt(0).mean()), "n_unique": np.nan},
    ])
    return pd.DataFrame(rows)


def _write(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse whether representation geometry predicts CoT recurrence and whether recurrence accounts for planning failure."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results-root", type=Path, help="Root containing model/CoTStrategy/.../results*.csv files.")
    source.add_argument("--trace-table", type=Path, help="Consolidated trace CSV with reasoning and trial/graph identifiers.")
    parser.add_argument("--multidimensional-dir", type=Path, required=True)
    parser.add_argument("--multidimensional-file", default="multidimensional_common_sample.csv")
    parser.add_argument("--model", default="gpt-4.1-2025-04-14")
    parser.add_argument("--strategy", default="CoTStrategy")
    parser.add_argument("--graph-namings", nargs="+", default=["names_naming", "random_naming"])
    parser.add_argument("--graph-order", default="sorted_nodes_sorted_edges")
    parser.add_argument("--aggregation", choices=["mean", "max", "early_mean"], default="early_mean")
    parser.add_argument("--early-decisions", type=int, default=3)
    parser.add_argument("--min-sentence-tokens", type=int, default=5)
    parser.add_argument("--min-ngram", type=int, default=4)
    parser.add_argument("--min-repeated-span", type=int, default=8)
    parser.add_argument("--severe-loop-min-span", type=int, default=80)
    parser.add_argument("--severe-loop-min-fraction", type=float, default=0.08)
    parser.add_argument("--severe-loop-min-sentence-block", type=int, default=10)
    parser.add_argument("--severe-loop-min-suffix-span", type=int, default=40)
    parser.add_argument("--min-sentence-gap", type=int, default=2)
    parser.add_argument("--semantic-threshold", type=float, default=0.92)
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    semantic = parser.add_mutually_exclusive_group()
    semantic.add_argument("--semantic", dest="semantic", action="store_true")
    semantic.add_argument("--no-semantic", dest="semantic", action="store_false")
    parser.set_defaults(semantic=False)
    parser.add_argument("--intervention-csv", type=Path)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--allow-unpaired-traces", action="store_true")
    parser.add_argument("--allow-unverified-input", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    if args.trace_table:
        traces = load_trace_table(args.trace_table)
        discovery_audit = pd.DataFrame([{"source_file": str(args.trace_table), "status": "consolidated_trace_table", "rows": len(traces)}])
    else:
        traces, discovery_audit = discover_trace_rows(
            args.results_root,
            model=args.model,
            strategy=args.strategy,
            graph_namings=args.graph_namings,
            graph_order=args.graph_order,
        )
    traces = _standardise_trace_columns(traces)
    _write(discovery_audit, output / "recurrence_trace_discovery_audit.csv")
    if args.allow_unpaired_traces:
        pair_audit = pd.DataFrame([{
            "pair_key_columns": "not_applied",
            "input_traces": int(len(traces)),
            "retained_traces": int(len(traces)),
            "retained_pairs": np.nan,
            "unpaired_traces_removed": 0,
        }])
    else:
        traces, pair_audit = restrict_to_paired_traces(traces)
    _write(pair_audit, output / "recurrence_pairing_audit.csv")
    _write(_input_audit(traces), output / "recurrence_input_audit.csv")

    config = RepetitionConfig(
        min_sentence_tokens=args.min_sentence_tokens,
        min_ngram=args.min_ngram,
        min_repeated_span=args.min_repeated_span,
        severe_loop_min_span=args.severe_loop_min_span,
        severe_loop_min_fraction=args.severe_loop_min_fraction,
        severe_loop_min_sentence_block=args.severe_loop_min_sentence_block,
        severe_loop_min_suffix_span=args.severe_loop_min_suffix_span,
        min_sentence_gap=args.min_sentence_gap,
        semantic_threshold=args.semantic_threshold,
        semantic_model=args.semantic_model,
        semantic_enabled=args.semantic,
    )
    metrics, steps = extract_all_repetition_metrics(traces, config, jobs=args.jobs)
    trace_metrics = traces.merge(metrics, on="trace_id", how="left", validate="one_to_one")
    if not steps.empty:
        _write(steps, output / "recurrence_sentence_steps.csv")

    decision_path = args.multidimensional_dir / args.multidimensional_file
    if not decision_path.exists():
        raise FileNotFoundError(f"Missing multidimensional sample: {decision_path}")
    decisions = _standardise_decision_columns(pd.read_csv(decision_path, low_memory=False))
    restriction_audit, restriction_failures = _restriction_audit(trace_metrics, decisions)
    _write(restriction_audit, output / "recurrence_restriction_audit.csv")
    if restriction_failures and not args.allow_unverified_input:
        raise ValueError("Input restriction checks failed: " + "; ".join(restriction_failures))
    spec, join_audit = choose_join_spec(trace_metrics, decisions)
    join_audit["selected"] = join_audit["join_spec"].eq(spec.label)
    _write(join_audit, output / "recurrence_join_spec_audit.csv")
    selected_coverage = float(join_audit.loc[join_audit["selected"], "coverage"].iloc[0])
    if selected_coverage < 0.5 and not args.allow_unverified_input:
        raise ValueError(
            f"Best automatic join ({spec.label}) covers only {selected_coverage:.1%} of trace keys. "
            "Inspect recurrence_join_spec_audit.csv and create a consolidated --trace-table with matching analysis_condition or task_desc_id."
        )
    trace_repr, match_audit = aggregate_representation_to_traces(
        trace_metrics,
        decisions,
        spec,
        early_decisions=args.early_decisions,
    )
    _write(match_audit, output / "recurrence_trace_match_audit.csv")
    analysis_data = materialise_trace_analysis_columns(trace_repr, args.aggregation)
    _write(analysis_data, output / "recurrence_trace_analysis_sample.csv")

    model_summary, fixed, variance = run_observational_models(analysis_data)
    focal_models, shapley = shapley_suppression(fixed)
    count_summary, count_coef = fit_count_models(analysis_data)
    onset_summary, onset_coef = fit_onset_hazard(steps, analysis_data)
    process_summary = process_accounting_summary(fixed)

    _write(model_summary, output / "recurrence_glmm_models.csv")
    _write(fixed, output / "recurrence_glmm_fixed_effects.csv")
    _write(variance, output / "recurrence_glmm_random_effects.csv")
    _write(focal_models, output / "recurrence_spread_decomposition.csv")
    _write(shapley, output / "recurrence_suppression_shapley.csv")
    _write(count_summary, output / "recurrence_count_models.csv")
    _write(count_coef, output / "recurrence_count_coefficients.csv")
    _write(onset_summary, output / "recurrence_onset_hazard_models.csv")
    _write(onset_coef, output / "recurrence_onset_hazard_coefficients.csv")
    _write(process_summary, output / "recurrence_process_accounting.csv")

    intervention_status = "not_requested"
    if args.intervention_csv:
        intervention_data, intervention_steps, intervention_summary, intervention_contrasts = run_intervention_analysis(
            args.intervention_csv,
            config,
            jobs=args.jobs,
            bootstrap_repetitions=args.bootstrap_repetitions,
            seed=args.seed,
        )
        _write(intervention_data, output / "recurrence_intervention_trace_metrics.csv")
        _write(intervention_steps, output / "recurrence_intervention_sentence_steps.csv")
        _write(intervention_summary, output / "recurrence_intervention_branch_summary.csv")
        _write(intervention_contrasts, output / "recurrence_intervention_paired_contrasts.csv")
        intervention_status = "completed"

    metadata = {
        "module": "analysis.semantic_ambiguity.cot_recurrence_mechanism",
        "model": args.model,
        "strategy": args.strategy,
        "graph_namings": args.graph_namings,
        "graph_order": args.graph_order,
        "aggregation": args.aggregation,
        "early_decisions": args.early_decisions,
        "join_spec": spec.label,
        "semantic_enabled": args.semantic,
        "semantic_model": args.semantic_model if args.semantic else None,
        "semantic_threshold": args.semantic_threshold,
        "repetition_config": config.__dict__,
        "traces_discovered": int(len(traces)),
        "traces_matched_to_representation": int(match_audit["representation_matched"].sum()),
        "intervention_status": intervention_status,
        "interpretation_guardrails": [
            "Task spread predicting recurrence is observational, not causal.",
            "Suppression must be assessed within people as well as pooled before it is used to explain the names penalty.",
            "Adding recurrence to the accuracy model is process accounting, not definitive causal mediation.",
            "Semantic recurrence thresholds require sensitivity analysis.",
        ],
    }
    (output / "recurrence_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved v11.8 recurrence analysis to {output}")
    print(f"Traces: {len(traces):,}; representation matched: {int(match_audit['representation_matched'].sum()):,}")
    if not fixed.empty:
        primary_models = {
            "loop::people_only", "loop::task_spread", "loop::task_spread_set_interaction",
            "loop::task_spread::people", "loop::task_spread::numbers",
            "loop_lenient::task_spread", "loop_strict::task_spread",
            "accuracy::people_only", "accuracy::add_loop", "accuracy::spread_and_loop",
        }
        focus = fixed[
            fixed["model_id"].isin(primary_models)
            & fixed["term"].isin(["is_people", "trace_z_task_context_spread", "loop_detected", "trace_z_task_context_spread_x_people"])
        ]
        if not focus.empty:
            print(focus[["model_id", "subset", "outcome", "term", "posterior_mean", "credible_95_low", "credible_95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
