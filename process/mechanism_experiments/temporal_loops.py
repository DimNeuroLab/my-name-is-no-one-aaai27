"""Temporal tests of recurrent CoT candidate paths.

No model calls are made. The script asks whether candidate recurrence begins
before visible answer commitment, whether recurrent traces recover, whether
fixed early token prefixes predict later failure on held-out graphs, and
whether recurrence in other prompt variants predicts length-limit failures.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import re
import sys
from typing import Callable

os.environ.setdefault("DSPY_CACHEDIR", "/tmp/thinkahead-dspy-cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis.mechanism_experiments.run import (
    NAMINGS,
    assign_stratified_folds,
    coordinate_edges,
    label_to_coordinate,
    load_map_json,
    load_run_outcomes,
    parse_emitted_path,
    stable_seed,
)
from analysis.mechanism_experiments.trace_dynamics import (
    all_candidate_paths,
    build_tokenizer,
    paired_graph_summary,
    path_similarity,
)


SEED = 20_260_723
PREFIX_LIMITS = (512, 1024)
BASE_CATEGORICAL = ["naming", "grid_size", "task_id"]
BASE_NUMERIC = ["depth_id"]
EARLY_NUMERIC = [
    "early_candidate_count",
    "early_has_candidate",
    "early_recurrence_fraction",
    "early_churn",
    "early_invalid_fraction",
    "early_sustained_loop",
    "early_impossibility_language",
]


def candidate_events(
    reasoning: str,
    emitted: list[tuple[int, int]],
    labels: dict[str, tuple[int, int]],
    edges: set[tuple[tuple[int, int], tuple[int, int]]],
) -> list[dict]:
    candidates = all_candidate_paths(reasoning, labels)
    seen: set[tuple[tuple[int, int], ...]] = set()
    events: list[dict] = []
    previous: list[tuple[int, int]] | None = None
    for index, (candidate, position, raw) in enumerate(candidates):
        key = tuple(candidate)
        repeated = key in seen
        event = {
            "index": index,
            "candidate": candidate,
            "key": key,
            "position": float(position),
            "raw": raw,
            "is_repeat": float(repeated),
            "is_immediate_repeat": float(
                previous is not None and key == tuple(previous)
            ),
            "is_delayed_return": float(
                repeated and previous is not None and key != tuple(previous)
            ),
            "is_novel": float(not repeated),
            "similarity_previous": (
                path_similarity(previous, candidate)
                if previous is not None
                else math.nan
            ),
            "similarity_final": path_similarity(candidate, emitted),
            "valid": float(
                len(candidate) == len(set(candidate))
                and all(edge in edges for edge in zip(candidate, candidate[1:]))
            ),
        }
        events.append(event)
        seen.add(key)
        previous = candidate
    return events


def sustained_onset(events: list[dict], window: int = 5, repeats: int = 3) -> int | None:
    """First window end containing >=3 exact returns to previously seen paths."""

    for end in range(window - 1, len(events)):
        start = end - window + 1
        if sum(event["is_repeat"] for event in events[start : end + 1]) >= repeats:
            return end
    return None


def three_novel_escape(events: list[dict], after: int) -> float:
    for index in range(after + 1, len(events) - 2):
        if all(event["is_novel"] for event in events[index : index + 3]):
            return 1.0
    return 0.0


def summarize_events(events: list[dict]) -> dict[str, float]:
    if not events:
        return {
            "candidate_count": math.nan,
            "any_recurrence": math.nan,
            "first_repeat_or_end": math.nan,
            "sustained_loop": math.nan,
            "sustained_onset_or_end": math.nan,
            "commitment_or_end": math.nan,
            "first_repeat_precedes_commitment": math.nan,
            "sustained_precedes_commitment": math.nan,
            "escape_after_sustained": math.nan,
            "post_sustained_novelty": math.nan,
            "recurrence_first_half": math.nan,
        }

    repeats = [event["is_repeat"] for event in events]
    repeat_indices = [i for i, value in enumerate(repeats) if value]
    committed = [
        i for i, event in enumerate(events) if event["similarity_final"] >= 0.8
    ]
    loop_index = sustained_onset(events)
    commitment_position = (
        events[committed[0]]["position"] if committed else 1.0
    )
    loop_position = events[loop_index]["position"] if loop_index is not None else 1.0
    after = events[loop_index + 1 :] if loop_index is not None else []
    return {
        "candidate_count": float(len(events)),
        "any_recurrence": float(bool(repeat_indices)),
        "first_repeat_or_end": (
            events[repeat_indices[0]]["position"] if repeat_indices else 1.0
        ),
        "sustained_loop": float(loop_index is not None),
        "sustained_onset_or_end": loop_position,
        "commitment_or_end": commitment_position,
        "first_repeat_precedes_commitment": float(
            bool(repeat_indices)
            and events[repeat_indices[0]]["position"] < commitment_position
        ),
        "sustained_precedes_commitment": float(
            loop_index is not None and loop_position < commitment_position
        ),
        "escape_after_sustained": (
            three_novel_escape(events, loop_index)
            if loop_index is not None
            else math.nan
        ),
        "post_sustained_novelty": (
            float(np.mean([event["is_novel"] for event in after]))
            if after
            else (0.0 if loop_index is not None else math.nan)
        ),
        "recurrence_first_half": float(
            np.mean(
                [
                    event["is_repeat"]
                    for event in events
                    if event["position"] <= 0.5
                ]
            )
        )
        if any(event["position"] <= 0.5 for event in events)
        else 0.0,
        "_sustained_onset_index": (
            float(loop_index) if loop_index is not None else math.nan
        ),
    }


def full_temporal_features(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache: dict[tuple[str, str], tuple[dict, set]] = {}
    rows: list[dict] = []
    event_rows: list[dict] = []
    for _, run in outcomes.iterrows():
        if not isinstance(run["reasoning"], str) or not isinstance(run["path"], str):
            continue
        key = (str(run["trial_id"]), str(run["naming"]))
        if key not in cache:
            map_json = load_map_json(ROOT, *key)
            labels = label_to_coordinate(map_json)
            cache[key] = (labels, coordinate_edges(map_json, labels))
        labels, edges = cache[key]
        emitted = parse_emitted_path(run["path"], labels)
        events = candidate_events(str(run["reasoning"]), emitted, labels, edges)
        summary = summarize_events(events)
        rows.append(
            {
                "trial_id": run["trial_id"],
                "task_id": int(run["task_id"]),
                "naming": run["naming"],
                "grid_size": run["grid_size"],
                "depth_id": int(run["depth_id"]),
                "reward": float(run["reward"]),
                "success": float(run["success"]),
                "severe_failure": float(run["reward"] < 0.5),
                **summary,
            }
        )
        for event in events:
            event_rows.append(
                {
                    "trial_id": run["trial_id"],
                    "task_id": int(run["task_id"]),
                    "naming": run["naming"],
                    "reward": float(run["reward"]),
                    "success": float(run["success"]),
                    "candidate_index": event["index"],
                    "position": event["position"],
                    "position_quartile": min(3, int(event["position"] * 4)),
                    "is_repeat": event["is_repeat"],
                    "is_immediate_repeat": event["is_immediate_repeat"],
                    "is_delayed_return": event["is_delayed_return"],
                    "similarity_previous": event["similarity_previous"],
                    "similarity_final": event["similarity_final"],
                    "valid": event["valid"],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(event_rows)


def prefix_summary(
    reasoning: str,
    emitted: list[tuple[int, int]],
    labels: dict[str, tuple[int, int]],
    edges: set[tuple[tuple[int, int], tuple[int, int]]],
) -> dict[str, float]:
    events = candidate_events(reasoning, emitted, labels, edges)
    if not events:
        return {
            "early_candidate_count": 0.0,
            "early_has_candidate": 0.0,
            "early_recurrence_fraction": 0.0,
            "early_immediate_repeat_fraction": 0.0,
            "early_delayed_return_fraction": 0.0,
            "early_churn": 0.0,
            "early_invalid_fraction": 0.0,
            "early_sustained_loop": 0.0,
            "early_impossibility_language": float(
                bool(
                    re.search(
                        r"\b(impossible|not possible|no valid path|best possible|"
                        r"cannot (?:visit|reach|include))\b",
                        reasoning,
                        re.IGNORECASE,
                    )
                )
            ),
        }
    churn = [
        1.0 - float(event["similarity_previous"])
        for event in events[1:]
        if not math.isnan(event["similarity_previous"])
    ]
    return {
        "early_candidate_count": float(len(events)),
        "early_has_candidate": 1.0,
        "early_recurrence_fraction": float(
            np.mean([event["is_repeat"] for event in events])
        ),
        "early_immediate_repeat_fraction": float(
            np.mean([event["is_immediate_repeat"] for event in events])
        ),
        "early_delayed_return_fraction": float(
            np.mean([event["is_delayed_return"] for event in events])
        ),
        "early_churn": float(np.mean(churn)) if churn else 0.0,
        "early_invalid_fraction": 1.0
        - float(np.mean([event["valid"] for event in events])),
        "early_sustained_loop": float(sustained_onset(events) is not None),
        "early_impossibility_language": float(
            bool(
                re.search(
                    r"\b(impossible|not possible|no valid path|best possible|"
                    r"cannot (?:visit|reach|include))\b",
                    reasoning,
                    re.IGNORECASE,
                )
            )
        ),
    }


def early_prefix_features(
    outcomes: pd.DataFrame, encoding
) -> pd.DataFrame:
    cache: dict[tuple[str, str], tuple[dict, set]] = {}
    rows: list[dict] = []
    for _, run in outcomes.iterrows():
        if not isinstance(run["reasoning"], str) or not isinstance(run["path"], str):
            continue
        reasoning = str(run["reasoning"])
        tokens = encoding.encode(reasoning)
        key = (str(run["trial_id"]), str(run["naming"]))
        if key not in cache:
            map_json = load_map_json(ROOT, *key)
            labels = label_to_coordinate(map_json)
            cache[key] = (labels, coordinate_edges(map_json, labels))
        labels, edges = cache[key]
        emitted = parse_emitted_path(run["path"], labels)
        for limit in PREFIX_LIMITS:
            prefix = encoding.decode(tokens[:limit])
            rows.append(
                {
                    "trial_id": run["trial_id"],
                    "task_id": int(run["task_id"]),
                    "naming": run["naming"],
                    "grid_size": run["grid_size"],
                    "depth_id": int(run["depth_id"]),
                    "reward": float(run["reward"]),
                    "success": float(run["success"]),
                    "severe_failure": float(run["reward"] < 0.5),
                    "prefix_tokens": limit,
                    "total_reasoning_tokens": len(tokens),
                    "eligible_early_prefix": float(len(tokens) >= limit + 256),
                    **prefix_summary(prefix, emitted, labels, edges),
                }
            )
    return pd.DataFrame(rows)


def fixed_prefix_representation_comparisons(
    prefixes: pd.DataFrame,
) -> pd.DataFrame:
    """Paired encoding contrasts at the same visible token budget."""

    metrics = [
        "early_candidate_count",
        "early_recurrence_fraction",
        "early_immediate_repeat_fraction",
        "early_delayed_return_fraction",
        "early_sustained_loop",
        "early_churn",
        "early_invalid_fraction",
    ]
    parts: list[pd.DataFrame] = []
    for limit in PREFIX_LIMITS:
        eligible = prefixes[
            (prefixes["prefix_tokens"] == limit)
            & (prefixes["eligible_early_prefix"] == 1)
        ]
        _, comparison = paired_graph_summary(
            eligible,
            metrics,
            family=f"fixed_prefix_{limit}",
        )
        comparison["prefix_tokens"] = limit
        parts.append(comparison)
    return pd.concat(parts, ignore_index=True)


def model_pipeline(
    categorical: list[str],
    numeric: list[str],
    *,
    classification: bool,
) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ]
    )
    estimator = (
        LogisticRegression(max_iter=3_000, C=1.0)
        if classification
        else Ridge(alpha=1.0)
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def out_of_fold_predictions(
    data: pd.DataFrame,
    fold_map: dict[str, int],
    numeric_features: list[str],
) -> pd.DataFrame:
    frame = data.copy()
    frame["task_id"] = frame["task_id"].astype(str)
    frame["fold"] = frame["trial_id"].map(fold_map)
    predictions: list[pd.DataFrame] = []
    for fold in sorted(frame["fold"].unique()):
        train = frame[frame["fold"] != fold]
        test = frame[frame["fold"] == fold].copy()
        reward_model = model_pipeline(
            BASE_CATEGORICAL, numeric_features, classification=False
        )
        failure_model = model_pipeline(
            BASE_CATEGORICAL, numeric_features, classification=True
        )
        reward_model.fit(train, train["reward"])
        failure_model.fit(train, train["severe_failure"])
        test["predicted_reward"] = reward_model.predict(test)
        test["predicted_severe_failure"] = failure_model.predict_proba(test)[:, 1]
        predictions.append(test)
    return pd.concat(predictions, ignore_index=True)


def prediction_metrics(predictions: pd.DataFrame, model_name: str) -> dict:
    reward_rho = spearmanr(
        predictions["reward"], predictions["predicted_reward"]
    ).statistic
    return {
        "model": model_name,
        "n_runs": len(predictions),
        "n_graphs": predictions["trial_id"].nunique(),
        "reward_spearman": float(reward_rho),
        "reward_mae": mean_absolute_error(
            predictions["reward"], predictions["predicted_reward"]
        ),
        "severe_failure_auc": roc_auc_score(
            predictions["severe_failure"],
            predictions["predicted_severe_failure"],
        ),
        "severe_failure_brier": brier_score_loss(
            predictions["severe_failure"],
            predictions["predicted_severe_failure"],
        ),
    }


def graph_bootstrap_prediction_delta(
    baseline: pd.DataFrame,
    augmented: pd.DataFrame,
    metric: Callable[[pd.DataFrame], float],
    *,
    iterations: int = 2_000,
    seed: int,
) -> tuple[float, float, float]:
    merged = baseline[
        [
            "trial_id",
            "task_id",
            "naming",
            "reward",
            "severe_failure",
            "predicted_reward",
            "predicted_severe_failure",
        ]
    ].merge(
        augmented[
            [
                "trial_id",
                "task_id",
                "naming",
                "predicted_reward",
                "predicted_severe_failure",
            ]
        ],
        on=["trial_id", "task_id", "naming"],
        suffixes=("_baseline", "_augmented"),
        validate="one_to_one",
    )
    graph_ids = merged["trial_id"].unique()
    graph_indices = {
        graph: np.flatnonzero(merged["trial_id"].to_numpy() == graph)
        for graph in graph_ids
    }
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(graph_ids, size=len(graph_ids), replace=True)
        indices = np.concatenate([graph_indices[graph] for graph in sampled])
        sample = merged.iloc[indices]
        try:
            deltas.append(metric(sample))
        except ValueError:
            continue
    point = metric(merged)
    low, high = np.quantile(deltas, [0.025, 0.975])
    return float(point), float(low), float(high)


def early_prediction_experiment(
    prefixes: pd.DataFrame, outcomes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_map = assign_stratified_folds(outcomes)
    metric_rows: list[dict] = []
    oof_rows: list[pd.DataFrame] = []
    for limit in PREFIX_LIMITS:
        data = prefixes[
            (prefixes["prefix_tokens"] == limit)
            & (prefixes["eligible_early_prefix"] == 1)
        ].copy()
        baseline = out_of_fold_predictions(data, fold_map, BASE_NUMERIC)
        augmented = out_of_fold_predictions(
            data, fold_map, BASE_NUMERIC + EARLY_NUMERIC
        )
        baseline["feature_set"] = "baseline"
        augmented["feature_set"] = "baseline_plus_early_trace"
        baseline["prefix_tokens"] = limit
        augmented["prefix_tokens"] = limit
        oof_rows.extend([baseline, augmented])
        for model_name, predictions in (
            ("baseline", baseline),
            ("baseline_plus_early_trace", augmented),
        ):
            metric_rows.append(
                {
                    "prefix_tokens": limit,
                    **prediction_metrics(predictions, model_name),
                }
            )

        delta_specs = {
            "reward_spearman_gain": lambda frame: float(
                spearmanr(frame["reward"], frame["predicted_reward_augmented"]).statistic
                - spearmanr(frame["reward"], frame["predicted_reward_baseline"]).statistic
            ),
            "reward_mae_improvement": lambda frame: float(
                mean_absolute_error(
                    frame["reward"], frame["predicted_reward_baseline"]
                )
                - mean_absolute_error(
                    frame["reward"], frame["predicted_reward_augmented"]
                )
            ),
            "severe_failure_auc_gain": lambda frame: float(
                roc_auc_score(
                    frame["severe_failure"],
                    frame["predicted_severe_failure_augmented"],
                )
                - roc_auc_score(
                    frame["severe_failure"],
                    frame["predicted_severe_failure_baseline"],
                )
            ),
            "severe_failure_brier_improvement": lambda frame: float(
                brier_score_loss(
                    frame["severe_failure"],
                    frame["predicted_severe_failure_baseline"],
                )
                - brier_score_loss(
                    frame["severe_failure"],
                    frame["predicted_severe_failure_augmented"],
                )
            ),
        }
        for name, metric in delta_specs.items():
            estimate, low, high = graph_bootstrap_prediction_delta(
                baseline,
                augmented,
                metric,
                seed=stable_seed(SEED, "early_prediction", limit, name),
            )
            metric_rows.append(
                {
                    "prefix_tokens": limit,
                    "model": name,
                    "n_runs": len(data),
                    "n_graphs": data["trial_id"].nunique(),
                    "estimate": estimate,
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                }
            )
    return pd.DataFrame(metric_rows), pd.concat(oof_rows, ignore_index=True)


def early_prediction_sensitivity(
    prefixes: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    """Show which 1024-token features and conditions drive prediction."""

    fold_map = assign_stratified_folds(outcomes)
    data = prefixes[
        (prefixes["prefix_tokens"] == 1024)
        & (prefixes["eligible_early_prefix"] == 1)
    ].copy()
    feature_sets = {
        "baseline": BASE_NUMERIC,
        "candidate_count": BASE_NUMERIC + ["early_candidate_count"],
        "recurrence": BASE_NUMERIC + ["early_recurrence_fraction"],
        "invalid_fraction": BASE_NUMERIC + ["early_invalid_fraction"],
        "sustained_loop": BASE_NUMERIC + ["early_sustained_loop"],
        "all_early_features": BASE_NUMERIC + EARLY_NUMERIC,
    }
    rows: list[dict] = []
    for condition in ("combined", *NAMINGS):
        subset = data if condition == "combined" else data[data["naming"] == condition]
        for name, features in feature_sets.items():
            predictions = out_of_fold_predictions(subset, fold_map, features)
            rows.append(
                {
                    "condition": condition,
                    "feature_set": name,
                    **prediction_metrics(predictions, name),
                }
            )
    return pd.DataFrame(rows)


def quartile_tables(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_bin = (
        events.groupby(
            ["trial_id", "task_id", "naming", "position_quartile"],
            as_index=False,
        )
        .agg(
            recurrence=("is_repeat", "mean"),
            candidate_change=("similarity_previous", lambda x: 1 - x.mean()),
            final_similarity=("similarity_final", "mean"),
            invalid_fraction=("valid", lambda x: 1 - x.mean()),
            candidate_events=("candidate_index", "size"),
        )
    )
    summary_rows: list[pd.DataFrame] = []
    comparison_rows: list[pd.DataFrame] = []
    for quartile in range(4):
        data = run_bin[run_bin["position_quartile"] == quartile]
        summary = (
            data.groupby("naming", as_index=False)
            .agg(
                recurrence=("recurrence", "mean"),
                candidate_change=("candidate_change", "mean"),
                final_similarity=("final_similarity", "mean"),
                invalid_fraction=("invalid_fraction", "mean"),
                candidate_events=("candidate_events", "sum"),
                n_runs=("trial_id", "size"),
            )
        )
        summary["position_quartile"] = quartile
        summary_rows.append(summary)
        _, comparison = paired_graph_summary(
            data,
            ["recurrence", "candidate_change", "final_similarity", "invalid_fraction"],
            family=f"quartile_{quartile}",
        )
        comparison["position_quartile"] = quartile
        comparison_rows.append(comparison)
    return pd.concat(summary_rows, ignore_index=True), pd.concat(
        comparison_rows, ignore_index=True
    )


def other_prompt_failure_features(
    temporal: pd.DataFrame, prefixes: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    names_temporal = temporal[temporal["naming"] == "names_naming"].copy()
    prefix_1024 = prefixes[
        (prefixes["naming"] == "names_naming")
        & (prefixes["prefix_tokens"] == 1024)
    ][
        [
            "trial_id",
            "task_id",
            "early_recurrence_fraction",
            "early_sustained_loop",
        ]
    ]
    source = names_temporal.merge(
        prefix_1024,
        on=["trial_id", "task_id"],
        how="left",
        validate="one_to_one",
    )
    targets = outcomes[outcomes["naming"] == "names_naming"].copy()
    rows: list[dict] = []
    for _, target in targets.iterrows():
        others = source[
            (source["trial_id"] == target["trial_id"])
            & (source["task_id"] != int(target["task_id"]))
        ]
        rows.append(
            {
                "trial_id": target["trial_id"],
                "task_id": int(target["task_id"]),
                "naming": "names_naming",
                "grid_size": target["grid_size"],
                "depth_id": int(target["depth_id"]),
                "length_failure": float(target["unusable"]),
                "other_prompt_recurrence": others["any_recurrence"].mean(),
                "other_prompt_sustained_loop": others["sustained_loop"].mean(),
                "other_prompt_early_recurrence": others[
                    "early_recurrence_fraction"
                ].mean(),
                "other_prompt_candidate_count": others["candidate_count"].mean(),
                "n_other_substantive": len(others),
            }
        )
    return pd.DataFrame(rows)


def failure_oof(
    data: pd.DataFrame,
    fold_map: dict[str, int],
    numeric_features: list[str],
) -> pd.DataFrame:
    frame = data.copy()
    frame["task_id"] = frame["task_id"].astype(str)
    frame["fold"] = frame["trial_id"].map(fold_map)
    predictions: list[pd.DataFrame] = []
    for fold in sorted(frame["fold"].unique()):
        train = frame[frame["fold"] != fold]
        test = frame[frame["fold"] == fold].copy()
        model = model_pipeline(
            ["grid_size", "task_id"], numeric_features, classification=True
        )
        model.fit(train, train["length_failure"])
        test["predicted_length_failure"] = model.predict_proba(test)[:, 1]
        predictions.append(test)
    return pd.concat(predictions, ignore_index=True)


def other_prompt_failure_experiment(
    features: pd.DataFrame, outcomes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_map = assign_stratified_folds(outcomes)
    baseline = failure_oof(features, fold_map, ["depth_id"])
    augmented_features = [
        "depth_id",
        "other_prompt_recurrence",
        "other_prompt_sustained_loop",
        "other_prompt_early_recurrence",
        "other_prompt_candidate_count",
        "n_other_substantive",
    ]
    augmented = failure_oof(features, fold_map, augmented_features)
    baseline["feature_set"] = "baseline"
    augmented["feature_set"] = "baseline_plus_other_prompt_dynamics"
    merged = baseline[
        [
            "trial_id",
            "task_id",
            "length_failure",
            "predicted_length_failure",
        ]
    ].merge(
        augmented[
            ["trial_id", "task_id", "predicted_length_failure"]
        ],
        on=["trial_id", "task_id"],
        suffixes=("_baseline", "_augmented"),
        validate="one_to_one",
    )
    rows = [
        {
            "model": "baseline",
            "n_runs": len(baseline),
            "n_graphs": baseline["trial_id"].nunique(),
            "length_failure_auc": roc_auc_score(
                baseline["length_failure"],
                baseline["predicted_length_failure"],
            ),
            "length_failure_brier": brier_score_loss(
                baseline["length_failure"],
                baseline["predicted_length_failure"],
            ),
        },
        {
            "model": "baseline_plus_other_prompt_dynamics",
            "n_runs": len(augmented),
            "n_graphs": augmented["trial_id"].nunique(),
            "length_failure_auc": roc_auc_score(
                augmented["length_failure"],
                augmented["predicted_length_failure"],
            ),
            "length_failure_brier": brier_score_loss(
                augmented["length_failure"],
                augmented["predicted_length_failure"],
            ),
        },
    ]
    graph_ids = merged["trial_id"].unique()
    graph_indices = {
        graph: np.flatnonzero(merged["trial_id"].to_numpy() == graph)
        for graph in graph_ids
    }
    rng = np.random.default_rng(stable_seed(SEED, "other_prompt_failure"))
    auc_deltas: list[float] = []
    brier_deltas: list[float] = []
    for _ in range(2_000):
        sampled = rng.choice(graph_ids, size=len(graph_ids), replace=True)
        indices = np.concatenate([graph_indices[graph] for graph in sampled])
        sample = merged.iloc[indices]
        if sample["length_failure"].nunique() < 2:
            continue
        auc_deltas.append(
            roc_auc_score(
                sample["length_failure"],
                sample["predicted_length_failure_augmented"],
            )
            - roc_auc_score(
                sample["length_failure"],
                sample["predicted_length_failure_baseline"],
            )
        )
        brier_deltas.append(
            brier_score_loss(
                sample["length_failure"],
                sample["predicted_length_failure_baseline"],
            )
            - brier_score_loss(
                sample["length_failure"],
                sample["predicted_length_failure_augmented"],
            )
        )
    point_auc = (
        roc_auc_score(
            merged["length_failure"],
            merged["predicted_length_failure_augmented"],
        )
        - roc_auc_score(
            merged["length_failure"],
            merged["predicted_length_failure_baseline"],
        )
    )
    point_brier = (
        brier_score_loss(
            merged["length_failure"],
            merged["predicted_length_failure_baseline"],
        )
        - brier_score_loss(
            merged["length_failure"],
            merged["predicted_length_failure_augmented"],
        )
    )
    for name, point, values in (
        ("auc_gain", point_auc, auc_deltas),
        ("brier_improvement", point_brier, brier_deltas),
    ):
        low, high = np.quantile(values, [0.025, 0.975])
        rows.append(
            {
                "model": name,
                "n_runs": len(merged),
                "n_graphs": len(graph_ids),
                "estimate": float(point),
                "bootstrap_ci_low": float(low),
                "bootstrap_ci_high": float(high),
            }
        )
    oof = pd.concat([baseline, augmented], ignore_index=True)
    return pd.DataFrame(rows), oof


def loop_outcome_summary(temporal: pd.DataFrame) -> pd.DataFrame:
    return (
        temporal.dropna(subset=["sustained_loop"])
        .groupby(["naming", "sustained_loop"], as_index=False)
        .agg(
            n_runs=("trial_id", "size"),
            reward=("reward", "mean"),
            success=("success", "mean"),
            severe_failure=("severe_failure", "mean"),
            escape_after_sustained=("escape_after_sustained", "mean"),
            post_sustained_novelty=("post_sustained_novelty", "mean"),
        )
    )


def select_loop_examples(
    temporal: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    raw = outcomes.dropna(subset=["reasoning"])
    loops = temporal[
        (temporal["naming"] == "names_naming")
        & (temporal["sustained_loop"] == 1)
    ].copy()
    selected = pd.concat(
        [
            loops[loops["success"] == 0].nsmallest(5, "sustained_onset_or_end"),
            loops[loops["success"] == 1].nsmallest(5, "sustained_onset_or_end"),
        ]
    ).drop_duplicates(["trial_id", "task_id"])
    rows: list[dict] = []
    for _, item in selected.iterrows():
        run = raw[
            (raw["trial_id"] == item["trial_id"])
            & (raw["task_id"].astype(int) == int(item["task_id"]))
            & (raw["naming"] == item["naming"])
        ].iloc[0]
        reasoning = str(run["reasoning"])
        center = int(item["sustained_onset_or_end"] * len(reasoning))
        snippet = reasoning[max(0, center - 350) : min(len(reasoning), center + 500)]
        rows.append(
            {
                "trial_id": item["trial_id"],
                "task_id": int(item["task_id"]),
                "reward": item["reward"],
                "success": item["success"],
                "onset_position": item["sustained_onset_or_end"],
                "precedes_commitment": item["sustained_precedes_commitment"],
                "escape": item["escape_after_sustained"],
                "onset_context": re.sub(r"\s+", " ", snippet),
            }
        )
    return pd.DataFrame(rows)


def make_figure(
    quartiles: pd.DataFrame,
    temporal_comparison: pd.DataFrame,
    early_metrics: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    q = quartiles.pivot(
        index="position_quartile", columns="naming", values="recurrence"
    )
    axes[0].plot(
        np.arange(4), q["random_naming"], "o-", label="Numeric", color="#4C78A8"
    )
    axes[0].plot(
        np.arange(4), q["names_naming"], "o-", label="Names", color="#F58518"
    )
    axes[0].set_xticks(np.arange(4), ["0–25%", "25–50%", "50–75%", "75–100%"])
    axes[0].set_ylabel("Fraction of candidate events recurring")
    axes[0].set_title("A  Recurrence over the trace", loc="left")
    axes[0].legend(frameon=False)

    comparison = temporal_comparison.set_index("metric")
    metrics = ["any_recurrence", "sustained_loop", "sustained_precedes_commitment"]
    x = np.arange(len(metrics))
    width = 0.35
    axes[1].bar(
        x - width / 2,
        [comparison.loc[m, "numeric_mean"] for m in metrics],
        width,
        label="Numeric",
        color="#4C78A8",
    )
    axes[1].bar(
        x + width / 2,
        [comparison.loc[m, "names_mean"] for m in metrics],
        width,
        label="Names",
        color="#F58518",
    )
    axes[1].set_xticks(
        x, ["Any\nrecurrence", "Sustained\nrecurrence", "Recurrence before\ncommitment"]
    )
    axes[1].set_ylabel("Fraction of traces")
    axes[1].set_title("B  Entry into recurrent states", loc="left")

    deltas = early_metrics[
        early_metrics["model"].isin(
            ["reward_spearman_gain", "severe_failure_auc_gain"]
        )
    ]
    labels = []
    values = []
    lows = []
    highs = []
    for _, row in deltas.iterrows():
        labels.append(
            f"{int(row['prefix_tokens'])}\\n"
            + ("Reward ρ" if row["model"] == "reward_spearman_gain" else "Failure AUC")
        )
        values.append(row["estimate"])
        lows.append(row["estimate"] - row["bootstrap_ci_low"])
        highs.append(row["bootstrap_ci_high"] - row["estimate"])
    axes[2].errorbar(
        np.arange(len(values)),
        values,
        yerr=np.vstack([lows, highs]),
        fmt="o",
        capsize=3,
        color="#54A24B",
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_xticks(np.arange(len(values)), labels)
    axes[2].set_ylabel("Gain from early-trace features")
    axes[2].set_title("C  Held-out temporal prediction", loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "temporal_loop_summary.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / "temporal_loop_summary.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fmt_ci(row: pd.Series) -> str:
    return (
        f"{row['estimate']:+.3f} [{row['bootstrap_ci_low']:+.3f}, "
        f"{row['bootstrap_ci_high']:+.3f}]"
    )


def write_report(
    temporal: pd.DataFrame,
    comparisons: pd.DataFrame,
    quartile_comparisons: pd.DataFrame,
    loop_outcomes: pd.DataFrame,
    recovery_comparisons: pd.DataFrame,
    fixed_prefix_comparisons: pd.DataFrame,
    early_metrics: pd.DataFrame,
    early_sensitivity: pd.DataFrame,
    failure_metrics: pd.DataFrame,
) -> None:
    comp = comparisons.set_index("metric")
    qcomp = quartile_comparisons[
        quartile_comparisons["metric"] == "recurrence"
    ].set_index("position_quartile")
    early_delta = early_metrics.set_index(["prefix_tokens", "model"])
    sensitivity = early_sensitivity.set_index(["condition", "feature_set"])
    failure = failure_metrics.set_index("model")

    def comparison_line(metric: str) -> str:
        row = comp.loc[metric]
        return (
            f"numeric {row['numeric_mean']:.3f}, names {row['names_mean']:.3f}, "
            f"difference {row['names_minus_numeric']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, {row['bootstrap_ci_high']:+.3f}], "
            f"Holm p={row['holm_p_within_family']:.3g}"
        )

    report = f"""# Temporal recurrence and early-prediction analysis

## Definitions

An exact recurrence occurs when an explicit candidate path repeats an earlier
candidate in the same trace after labels are mapped to graph coordinates.
The primary sustained-recurrence state is detected when at least three of five
consecutive candidate events are returns to previously seen paths. Commitment
is a visible-trace proxy: the first candidate with normalized LCS similarity
of at least .8 to the emitted final path.

## Entry and temporal order

- Any recurrence: {comparison_line('any_recurrence')}
- First recurrence or trace end: {comparison_line('first_repeat_or_end')}
- Sustained recurrence: {comparison_line('sustained_loop')}
- Sustained onset or trace end: {comparison_line('sustained_onset_or_end')}
- First recurrence before commitment: {comparison_line('first_repeat_precedes_commitment')}
- Sustained recurrence before commitment: {comparison_line('sustained_precedes_commitment')}
- Recurrence in the first half: {comparison_line('recurrence_first_half')}

The names-minus-numeric recurrence difference by trace-position quartile was:

"""
    for quartile in range(4):
        row = qcomp.loc[quartile]
        report += (
            f"- Q{quartile + 1}: {row['names_minus_numeric']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, "
            f"{row['bootstrap_ci_high']:+.3f}], "
            f"Holm p={row['holm_p_within_family']:.3g}\n"
        )

    report += "\n## Outcomes after sustained recurrence\n\n"
    for _, row in loop_outcomes.iterrows():
        label = "loop" if row["sustained_loop"] == 1 else "no loop"
        report += (
            f"- {row['naming']} / {label}: n={int(row['n_runs'])}, "
            f"reward={row['reward']:.3f}, success={row['success']:.3f}, "
            f"severe failure={row['severe_failure']:.3f}"
        )
        if row["sustained_loop"] == 1:
            report += (
                f", three-novel-candidate escape={row['escape_after_sustained']:.3f}, "
                f"post-onset novelty={row['post_sustained_novelty']:.3f}"
            )
        report += "\n"

    report += (
        "\nPaired recovery sensitivity among task pairs with sustained "
        "recurrence in both encodings:\n\n"
    )
    for _, row in recovery_comparisons.iterrows():
        report += (
            f"- {row['metric']}: numeric {row['numeric_mean']:.3f}, "
            f"names {row['names_mean']:.3f}, names-minus-numeric "
            f"{row['names_minus_numeric']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, "
            f"{row['bootstrap_ci_high']:+.3f}], Holm "
            f"p={row['holm_p_within_family']:.3g}\n"
        )

    report += "\n## Fixed-budget recurrence decomposition\n\n"
    report += (
        "These paired representation contrasts use exactly the first 512 or "
        "1,024 reasoning tokens. Immediate repetition copies the preceding "
        "candidate; a delayed return revisits an older candidate after at "
        "least one different candidate.\n\n"
    )
    for limit in PREFIX_LIMITS:
        report += f"{limit} tokens:\n\n"
        subset = fixed_prefix_comparisons[
            fixed_prefix_comparisons["prefix_tokens"] == limit
        ]
        for _, row in subset.iterrows():
            report += (
                f"- {row['metric']}: numeric {row['numeric_mean']:.3f}, "
                f"names {row['names_mean']:.3f}, difference "
                f"{row['names_minus_numeric']:+.3f}, 95% CI "
                f"[{row['bootstrap_ci_low']:+.3f}, "
                f"{row['bootstrap_ci_high']:+.3f}], Holm "
                f"p={row['holm_p_within_family']:.3g}\n"
            )

    report += "\n## Held-out prediction from fixed early prefixes\n\n"
    for limit in PREFIX_LIMITS:
        for metric in (
            "reward_spearman_gain",
            "reward_mae_improvement",
            "severe_failure_auc_gain",
            "severe_failure_brier_improvement",
        ):
            row = early_delta.loc[(limit, metric)]
            report += f"- {limit} tokens / {metric}: {fmt_ci(row)}\n"

    report += "\nAt 1,024 tokens, the principal feature-ablation results were:\n\n"
    for condition in ("combined", "random_naming", "names_naming"):
        pieces = []
        for feature_set in (
            "baseline",
            "recurrence",
            "invalid_fraction",
            "all_early_features",
        ):
            row = sensitivity.loc[(condition, feature_set)]
            pieces.append(
                f"{feature_set} rho={row['reward_spearman']:.3f}, "
                f"AUC={row['severe_failure_auc']:.3f}"
            )
        report += f"- {condition}: " + "; ".join(pieces) + "\n"

    report += "\n## Predicting length-limit failures from other prompts\n\n"
    report += (
        f"- Baseline AUC: {failure.loc['baseline', 'length_failure_auc']:.3f}\n"
        f"- With other-prompt dynamics: "
        f"{failure.loc['baseline_plus_other_prompt_dynamics', 'length_failure_auc']:.3f}\n"
        f"- AUC gain: {fmt_ci(failure.loc['auc_gain'])}\n"
        f"- Brier improvement: {fmt_ci(failure.loc['brier_improvement'])}\n"
    )
    report += """

## Interpretation

Fixed-prefix analyses are temporally prior to the remainder of the visible
trace and are evaluated on held-out graphs. They are therefore stronger than
full-trace correlations, but they remain observational: visible CoT need not
faithfully reveal latent computation, and only substantive traces can be
analyzed directly. The encoding difference in recurrence is already visible
in the first quartile. However, conditional timing does not show that names
traces enter recurrence earlier once recurrence occurs, and the sustained-loop
before-commitment contrast is not reliable. Recurrence is therefore best
treated as an early-emerging process marker or amplifier, not an identified
initial cause. Other-prompt prediction of length failures tests a shared graph
susceptibility; it does not recover the missing partial text.
"""
    (RESULTS / "temporal_loop_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer-file",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "resources" / "o200k_base.tiktoken",
    )
    args = parser.parse_args()
    encoding = build_tokenizer(args.tokenizer_file)
    outcomes = load_run_outcomes(ROOT)
    outcomes["task_id"] = outcomes["task_id"].astype(int)

    print("Extracting full temporal candidate events...", flush=True)
    temporal, events = full_temporal_features(outcomes)
    temporal.to_csv(RESULTS / "temporal_run_features.csv", index=False)
    events.to_csv(RESULTS / "temporal_candidate_events.csv", index=False)

    temporal_metrics = [
        "any_recurrence",
        "first_repeat_or_end",
        "sustained_loop",
        "sustained_onset_or_end",
        "first_repeat_precedes_commitment",
        "sustained_precedes_commitment",
        "recurrence_first_half",
    ]
    temporal_graph, temporal_comparison = paired_graph_summary(
        temporal, temporal_metrics, family="temporal_primary"
    )
    temporal_graph.to_csv(RESULTS / "temporal_graph_level.csv", index=False)
    temporal_comparison.to_csv(
        RESULTS / "temporal_comparisons.csv", index=False
    )
    quartiles, quartile_comparisons = quartile_tables(events)
    quartiles.to_csv(RESULTS / "temporal_quartile_summary.csv", index=False)
    quartile_comparisons.to_csv(
        RESULTS / "temporal_quartile_comparisons.csv", index=False
    )
    loop_outcomes = loop_outcome_summary(temporal)
    loop_outcomes.to_csv(RESULTS / "temporal_loop_outcomes.csv", index=False)
    _, recovery_comparison = paired_graph_summary(
        temporal,
        ["escape_after_sustained", "post_sustained_novelty"],
        family="recovery_sensitivity",
    )
    recovery_comparison.to_csv(
        RESULTS / "temporal_recovery_comparisons.csv", index=False
    )

    print("Extracting fixed token prefixes and running held-out tests...", flush=True)
    prefixes = early_prefix_features(outcomes, encoding)
    prefixes.to_csv(RESULTS / "early_prefix_features.csv", index=False)
    fixed_prefix_comparisons = fixed_prefix_representation_comparisons(prefixes)
    fixed_prefix_comparisons.to_csv(
        RESULTS / "fixed_prefix_representation_comparisons.csv",
        index=False,
    )
    early_metrics, early_oof = early_prediction_experiment(prefixes, outcomes)
    early_metrics.to_csv(RESULTS / "early_prediction_metrics.csv", index=False)
    early_oof.to_csv(RESULTS / "early_prediction_oof.csv", index=False)
    early_sensitivity = early_prediction_sensitivity(prefixes, outcomes)
    early_sensitivity.to_csv(
        RESULTS / "early_prediction_sensitivity.csv", index=False
    )

    print("Testing cross-prompt prediction of length-limit failures...", flush=True)
    failure_features = other_prompt_failure_features(temporal, prefixes, outcomes)
    failure_features.to_csv(
        RESULTS / "other_prompt_failure_features.csv", index=False
    )
    failure_metrics, failure_oof_predictions = other_prompt_failure_experiment(
        failure_features, outcomes
    )
    failure_metrics.to_csv(
        RESULTS / "other_prompt_failure_metrics.csv", index=False
    )
    failure_oof_predictions.to_csv(
        RESULTS / "other_prompt_failure_oof.csv", index=False
    )

    examples = select_loop_examples(temporal, outcomes)
    examples.to_csv(RESULTS / "temporal_loop_examples.csv", index=False)
    make_figure(quartiles, temporal_comparison, early_metrics)
    write_report(
        temporal,
        temporal_comparison,
        quartile_comparisons,
        loop_outcomes,
        recovery_comparison,
        fixed_prefix_comparisons,
        early_metrics,
        early_sensitivity,
        failure_metrics,
    )
    print(f"Wrote temporal-loop analysis to {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
