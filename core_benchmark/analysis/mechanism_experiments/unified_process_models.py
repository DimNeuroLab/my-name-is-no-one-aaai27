"""Held-out process comparison for representation-dependent CoT dynamics.

This analysis joins three questions that were previously reported separately:

1. When, in a fixed token budget, do names traces begin to diverge?
2. Does temporal history predict the next candidate recurrence on held-out
   graphs better than history-independent noise?
3. Do early trace features predict later outcome beyond input length, graph
   size, depth, and prompt wording?

The candidate-sequence models are deliberately small:

* independent Bernoulli recurrence;
* observable first-order Markov recurrence;
* a two-state hidden Markov model with normal and sticky states.

All models are fitted on four graph folds and scored on the fifth. Simulation
holds each held-out trace's number of candidate events fixed, so differences in
sustained recurrence and escape reflect temporal ordering rather than more
opportunities. No language-model calls are made.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
from typing import Iterable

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
from scipy.optimize import minimize
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from scipy.stats import spearmanr
import statsmodels.formula.api as smf

from analysis.mechanism_experiments.run import (
    NAMINGS,
    assign_stratified_folds,
    coordinate_edges,
    holm_adjust,
    label_to_coordinate,
    load_map_json,
    load_run_outcomes,
    parse_emitted_path,
    stable_seed,
)
from analysis.mechanism_experiments.temporal_loops import (
    BASE_CATEGORICAL,
    candidate_events,
    model_pipeline,
    prefix_summary,
)
from analysis.mechanism_experiments.trace_dynamics import (
    bootstrap_mean_ci,
    build_tokenizer,
)


SEED = 20_260_723
PREFIX_LIMITS = (256, 512, 768, 1024)
SEQUENCE_FAMILIES = ("independent", "markov", "sticky_hmm")
DISPLAY = {
    "random_naming": "Numeric",
    "names_naming": "Names",
    "independent": "Independent",
    "markov": "One-step Markov",
    "sticky_hmm": "Latent sticky state",
}
COLORS = {
    "random_naming": "#4C78A8",
    "names_naming": "#F58518",
    "independent": "#4C78A8",
    "markov": "#F58518",
    "sticky_hmm": "#54A24B",
}


def safe_log(value: float) -> float:
    return math.log(min(max(value, 1e-10), 1.0 - 1e-10))


def sequence_metrics(sequence: np.ndarray) -> dict[str, float]:
    values = sequence.astype(int).tolist()
    sustained_index: int | None = None
    for end in range(4, len(values)):
        if sum(values[end - 4 : end + 1]) >= 3:
            sustained_index = end
            break

    longest = 0
    current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)

    sustained = float(sustained_index is not None)
    escaped = 0.0
    post_novelty = math.nan
    if sustained_index is not None:
        after = values[sustained_index + 1 :]
        post_novelty = float(np.mean([1 - value for value in after])) if after else 0.0
        escaped = float(
            any(
                after[index : index + 3] == [0, 0, 0]
                for index in range(max(0, len(after) - 2))
            )
        )
    return {
        "recurrence_fraction": float(np.mean(values)) if values else 0.0,
        "any_recurrence": float(any(values)),
        "sustained_recurrence": sustained,
        "escape_joint": sustained * escaped,
        "post_novelty_joint": (
            sustained * post_novelty if not math.isnan(post_novelty) else 0.0
        ),
        "longest_repeat_run": float(longest),
    }


def candidate_sequences(
    events: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    metadata = outcomes[
        ["trial_id", "task_id", "naming", "grid_size", "depth_id"]
    ].drop_duplicates().copy()
    metadata["task_id"] = metadata["task_id"].astype(int)
    rows: list[dict] = []
    for keys, group in events.sort_values("candidate_index").groupby(
        ["trial_id", "task_id", "naming"],
        sort=False,
    ):
        sequence = group["is_repeat"].astype(int).to_numpy()
        if len(sequence) < 2:
            continue
        metrics = sequence_metrics(sequence)
        rows.append(
            {
                "trial_id": keys[0],
                "task_id": int(keys[1]),
                "naming": keys[2],
                "sequence": sequence,
                "n_events": len(sequence),
                **metrics,
            }
        )
    frame = pd.DataFrame(rows)
    return frame.merge(
        metadata,
        on=["trial_id", "task_id", "naming"],
        how="left",
        validate="one_to_one",
    )


def fit_independent(sequences: Iterable[np.ndarray]) -> dict[str, float]:
    total = 0
    repeats = 0
    for sequence in sequences:
        total += len(sequence)
        repeats += int(sequence.sum())
    return {"p": (repeats + 0.5) / (total + 1.0)}


def fit_markov(sequences: Iterable[np.ndarray]) -> dict[str, float]:
    initial_total = 0
    initial_repeat = 0
    transition_total = np.zeros(2, dtype=float)
    transition_repeat = np.zeros(2, dtype=float)
    for sequence in sequences:
        initial_total += 1
        initial_repeat += int(sequence[0])
        for previous, current in zip(sequence[:-1], sequence[1:]):
            transition_total[int(previous)] += 1
            transition_repeat[int(previous)] += int(current)
    return {
        "initial": (initial_repeat + 0.5) / (initial_total + 1.0),
        "p_after_0": (transition_repeat[0] + 0.5) / (transition_total[0] + 1.0),
        "p_after_1": (transition_repeat[1] + 0.5) / (transition_total[1] + 1.0),
    }


def hmm_log_likelihood(sequence: np.ndarray, parameters: np.ndarray) -> float:
    p_normal, p_sticky, enter, exit_probability, initial_sticky = parameters
    transition = np.array(
        [
            [1.0 - enter, enter],
            [exit_probability, 1.0 - exit_probability],
        ]
    )
    alpha = np.array([1.0 - initial_sticky, initial_sticky])
    log_likelihood = 0.0
    emissions = np.array([p_normal, p_sticky])
    for index, observation in enumerate(sequence):
        if index:
            alpha = alpha @ transition
        likelihood = emissions if observation else 1.0 - emissions
        alpha *= likelihood
        scale = float(alpha.sum())
        if scale <= 0:
            return -1e12
        log_likelihood += math.log(scale)
        alpha /= scale
    return log_likelihood


def padded_sequences(
    sequences: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    maximum = max(len(sequence) for sequence in sequences)
    observations = np.zeros((len(sequences), maximum), dtype=np.int8)
    active = np.zeros((len(sequences), maximum), dtype=bool)
    for index, sequence in enumerate(sequences):
        observations[index, : len(sequence)] = sequence
        active[index, : len(sequence)] = True
    return observations, active


def hmm_total_log_likelihood(
    observations: np.ndarray,
    active: np.ndarray,
    parameters: np.ndarray,
) -> float:
    """Vectorized forward likelihood for all variable-length sequences."""

    p_normal, p_sticky, enter, exit_probability, initial_sticky = parameters
    transition = np.array(
        [
            [1.0 - enter, enter],
            [exit_probability, 1.0 - exit_probability],
        ]
    )
    emissions = np.array([p_normal, p_sticky])
    alpha = np.repeat(
        np.array([[1.0 - initial_sticky, initial_sticky]]),
        len(observations),
        axis=0,
    )
    total = 0.0
    for position in range(observations.shape[1]):
        rows = active[:, position]
        if not rows.any():
            break
        if position:
            alpha[rows] = alpha[rows] @ transition
        current = observations[rows, position]
        likelihood = np.where(
            current[:, None] == 1,
            emissions[None, :],
            1.0 - emissions[None, :],
        )
        alpha[rows] *= likelihood
        scales = alpha[rows].sum(axis=1)
        if np.any(scales <= 0):
            return -1e12
        total += float(np.log(scales).sum())
        alpha[rows] /= scales[:, None]
    return total


def fit_sticky_hmm(
    sequences: list[np.ndarray],
    *,
    seed: int,
) -> dict[str, float]:
    bounds = [
        (0.001, 0.65),
        (0.20, 0.999),
        (0.0001, 0.40),
        (0.0001, 0.95),
        (0.0001, 0.60),
    ]
    observations, active = padded_sequences(sequences)

    def objective(parameters: np.ndarray) -> float:
        p_normal, p_sticky = parameters[:2]
        penalty = 0.0
        if p_sticky < p_normal + 0.05:
            penalty = 100_000.0 * (p_normal + 0.05 - p_sticky) ** 2
        return (
            -hmm_total_log_likelihood(observations, active, parameters)
            + penalty
        )

    marginal = fit_independent(sequences)["p"]
    starts = [
        np.array([max(0.01, marginal * 0.55), min(0.95, marginal + 0.35), 0.03, 0.25, 0.08]),
        np.array([max(0.01, marginal * 0.75), min(0.98, marginal + 0.50), 0.01, 0.08, 0.04]),
        np.array([max(0.01, marginal * 0.40), min(0.90, marginal + 0.25), 0.08, 0.45, 0.12]),
    ]
    rng = np.random.default_rng(seed)
    starts.extend(
        [
            np.array(
                [
                    rng.uniform(0.02, min(0.4, max(0.03, marginal))),
                    rng.uniform(max(0.3, marginal + 0.1), 0.95),
                    rng.uniform(0.005, 0.15),
                    rng.uniform(0.03, 0.6),
                    rng.uniform(0.01, 0.25),
                ]
            )
            for _ in range(3)
        ]
    )
    fits = [
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 250, "ftol": 1e-10},
        )
        for start in starts
    ]
    selected = min(fits, key=lambda result: result.fun)
    if not selected.success:
        raise RuntimeError(f"Sticky HMM did not converge: {selected.message}")
    names = ["p_normal", "p_sticky", "enter", "exit", "initial_sticky"]
    return dict(zip(names, selected.x))


def sequence_log_likelihood(
    sequence: np.ndarray,
    family: str,
    parameters: dict[str, float],
) -> float:
    if family == "independent":
        p = parameters["p"]
        return float(sum(safe_log(p if value else 1.0 - p) for value in sequence))
    if family == "markov":
        likelihood = safe_log(
            parameters["initial"] if sequence[0] else 1.0 - parameters["initial"]
        )
        for previous, current in zip(sequence[:-1], sequence[1:]):
            p = parameters[f"p_after_{int(previous)}"]
            likelihood += safe_log(p if current else 1.0 - p)
        return likelihood
    values = np.array(
        [
            parameters["p_normal"],
            parameters["p_sticky"],
            parameters["enter"],
            parameters["exit"],
            parameters["initial_sticky"],
        ]
    )
    return hmm_log_likelihood(sequence, values)


def simulate_sequence(
    length: int,
    family: str,
    parameters: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    if family == "independent":
        return (rng.random(length) < parameters["p"]).astype(int)
    if family == "markov":
        values = np.zeros(length, dtype=int)
        values[0] = int(rng.random() < parameters["initial"])
        for index in range(1, length):
            values[index] = int(
                rng.random() < parameters[f"p_after_{values[index - 1]}"]
            )
        return values

    state = int(rng.random() < parameters["initial_sticky"])
    values = np.zeros(length, dtype=int)
    for index in range(length):
        emission = parameters["p_sticky"] if state else parameters["p_normal"]
        values[index] = int(rng.random() < emission)
        if state:
            state = int(not (rng.random() < parameters["exit"]))
        else:
            state = int(rng.random() < parameters["enter"])
    return values


def expected_simulation_metrics(
    length: int,
    family: str,
    parameters: dict[str, float],
    *,
    seed: int,
    repetitions: int = 300,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    rows = [
        sequence_metrics(simulate_sequence(length, family, parameters, rng))
        for _ in range(repetitions)
    ]
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in rows[0]
    }


def cross_validated_sequence_models(
    sequences: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_map = assign_stratified_folds(outcomes)
    run_rows: list[dict] = []
    parameter_rows: list[dict] = []
    for naming in NAMINGS:
        condition = sequences[sequences["naming"] == naming]
        for fold in range(5):
            train = condition[condition["trial_id"].map(fold_map) != fold]
            test = condition[condition["trial_id"].map(fold_map) == fold]
            training_sequences = train["sequence"].tolist()
            parameters_by_family = {
                "independent": fit_independent(training_sequences),
                "markov": fit_markov(training_sequences),
                "sticky_hmm": fit_sticky_hmm(
                    training_sequences,
                    seed=stable_seed(SEED, naming, fold, "hmm"),
                ),
            }
            for family, parameters in parameters_by_family.items():
                parameter_rows.append(
                    {
                        "naming": naming,
                        "fold": fold,
                        "family": family,
                        **parameters,
                    }
                )
                for _, run in test.iterrows():
                    predicted = expected_simulation_metrics(
                        int(run["n_events"]),
                        family,
                        parameters,
                        seed=stable_seed(
                            SEED,
                            run["trial_id"],
                            int(run["task_id"]),
                            naming,
                            family,
                        ),
                    )
                    run_rows.append(
                        {
                            "trial_id": run["trial_id"],
                            "task_id": int(run["task_id"]),
                            "naming": naming,
                            "fold": fold,
                            "family": family,
                            "n_events": int(run["n_events"]),
                            "log_likelihood": sequence_log_likelihood(
                                run["sequence"], family, parameters
                            ),
                            **{
                                f"observed_{metric}": run[metric]
                                for metric in [
                                    "recurrence_fraction",
                                    "any_recurrence",
                                    "sustained_recurrence",
                                    "escape_joint",
                                    "post_novelty_joint",
                                    "longest_repeat_run",
                                ]
                            },
                            **{
                                f"predicted_{metric}": value
                                for metric, value in predicted.items()
                            },
                        }
                    )

    runs = pd.DataFrame(run_rows)
    cv = (
        runs.groupby(["naming", "family"], as_index=False)
        .agg(
            n_runs=("trial_id", "size"),
            n_graphs=("trial_id", "nunique"),
            total_events=("n_events", "sum"),
            total_log_likelihood=("log_likelihood", "sum"),
        )
    )
    cv["nll_per_event"] = -cv["total_log_likelihood"] / cv["total_events"]

    diagnostic_rows: list[dict] = []
    for (naming, family), group in runs.groupby(["naming", "family"]):
        observed_loop = group["observed_sustained_recurrence"].sum()
        predicted_loop = group["predicted_sustained_recurrence"].sum()
        diagnostic_rows.append(
            {
                "naming": naming,
                "family": family,
                "observed_recurrence_fraction": np.average(
                    group["observed_recurrence_fraction"],
                    weights=group["n_events"],
                ),
                "predicted_recurrence_fraction": np.average(
                    group["predicted_recurrence_fraction"],
                    weights=group["n_events"],
                ),
                "observed_sustained_recurrence": group[
                    "observed_sustained_recurrence"
                ].mean(),
                "predicted_sustained_recurrence": group[
                    "predicted_sustained_recurrence"
                ].mean(),
                "observed_escape_after_sustained": (
                    group["observed_escape_joint"].sum() / observed_loop
                    if observed_loop
                    else math.nan
                ),
                "predicted_escape_after_sustained": (
                    group["predicted_escape_joint"].sum() / predicted_loop
                    if predicted_loop
                    else math.nan
                ),
                "observed_longest_repeat_run": group[
                    "observed_longest_repeat_run"
                ].mean(),
                "predicted_longest_repeat_run": group[
                    "predicted_longest_repeat_run"
                ].mean(),
            }
        )
    diagnostics = pd.DataFrame(diagnostic_rows)
    deltas = sequence_nll_bootstrap(runs)
    return runs, pd.DataFrame(parameter_rows), cv, diagnostics.merge(
        deltas,
        on=["naming", "family"],
        how="left",
    )


def sequence_nll_bootstrap(
    runs: pd.DataFrame,
    *,
    iterations: int = 2_000,
) -> pd.DataFrame:
    rows: list[dict] = []
    for naming in NAMINGS:
        condition = runs[runs["naming"] == naming]
        wide_ll = condition.pivot_table(
            index=["trial_id", "task_id"],
            columns="family",
            values="log_likelihood",
            aggfunc="first",
        )
        events = condition.drop_duplicates(["trial_id", "task_id"])[
            ["trial_id", "task_id", "n_events"]
        ].set_index(["trial_id", "task_id"])
        frame = wide_ll.join(events).reset_index()
        graph_ids = frame["trial_id"].unique()
        graph_indices = {
            graph: np.flatnonzero(frame["trial_id"].to_numpy() == graph)
            for graph in graph_ids
        }
        rng = np.random.default_rng(stable_seed(SEED, naming, "nll_bootstrap"))
        for family in ("markov", "sticky_hmm"):
            point = float(
                (
                    frame[family].sum() - frame["independent"].sum()
                )
                / frame["n_events"].sum()
            )
            samples: list[float] = []
            for _ in range(iterations):
                sampled = rng.choice(graph_ids, size=len(graph_ids), replace=True)
                indices = np.concatenate([graph_indices[graph] for graph in sampled])
                sample = frame.iloc[indices]
                samples.append(
                    float(
                        (
                            sample[family].sum()
                            - sample["independent"].sum()
                        )
                        / sample["n_events"].sum()
                    )
                )
            low, high = np.quantile(samples, [0.025, 0.975])
            rows.append(
                {
                    "naming": naming,
                    "family": family,
                    "nll_improvement_vs_independent": point,
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "nll_improvement_vs_markov": (
                        0.0 if family == "markov" else np.nan
                    ),
                    "markov_bootstrap_ci_low": (
                        0.0 if family == "markov" else np.nan
                    ),
                    "markov_bootstrap_ci_high": (
                        0.0 if family == "markov" else np.nan
                    ),
                }
            )
        hmm_point = float(
            (frame["sticky_hmm"].sum() - frame["markov"].sum())
            / frame["n_events"].sum()
        )
        hmm_samples: list[float] = []
        for _ in range(iterations):
            sampled = rng.choice(graph_ids, size=len(graph_ids), replace=True)
            indices = np.concatenate([graph_indices[graph] for graph in sampled])
            sample = frame.iloc[indices]
            hmm_samples.append(
                float(
                    (
                        sample["sticky_hmm"].sum()
                        - sample["markov"].sum()
                    )
                    / sample["n_events"].sum()
                )
            )
        hmm_low, hmm_high = np.quantile(hmm_samples, [0.025, 0.975])
        rows[-1].update(
            {
                "nll_improvement_vs_markov": hmm_point,
                "markov_bootstrap_ci_low": float(hmm_low),
                "markov_bootstrap_ci_high": float(hmm_high),
            }
        )
        rows.append(
            {
                "naming": naming,
                "family": "independent",
                "nll_improvement_vs_independent": 0.0,
                "bootstrap_ci_low": 0.0,
                "bootstrap_ci_high": 0.0,
                "nll_improvement_vs_markov": np.nan,
                "markov_bootstrap_ci_low": np.nan,
                "markov_bootstrap_ci_high": np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_prefixes(
    outcomes: pd.DataFrame,
    tokenizer,
) -> pd.DataFrame:
    prompt_features = pd.read_csv(RESULTS / "prompt_features.csv")
    cache: dict[tuple[str, str], tuple[dict, set]] = {}
    rows: list[dict] = []
    substantive = outcomes.dropna(subset=["reasoning", "path"])
    for _, run in substantive.iterrows():
        key = (str(run["trial_id"]), str(run["naming"]))
        if key not in cache:
            map_json = load_map_json(ROOT, *key)
            labels = label_to_coordinate(map_json)
            cache[key] = (labels, coordinate_edges(map_json, labels))
        labels, edges = cache[key]
        reasoning = str(run["reasoning"])
        tokens = tokenizer.encode(reasoning)
        emitted = parse_emitted_path(run["path"], labels)
        for limit in PREFIX_LIMITS:
            prefix = tokenizer.decode(tokens[:limit])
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
    frame = pd.DataFrame(rows)
    return frame.merge(
        prompt_features[
            [
                "trial_id",
                "task_id",
                "naming",
                "prompt_tokens",
                "n_nodes",
                "optimal_path_length",
            ]
        ],
        on=["trial_id", "task_id", "naming"],
        how="left",
        validate="many_to_one",
    )


def paired_prefix_trajectory(prefixes: pd.DataFrame) -> pd.DataFrame:
    prefixes = prefixes.copy()
    opportunities = prefixes["early_candidate_count"] - 1.0
    prefixes["early_recurrence_per_transition"] = np.where(
        opportunities > 0,
        prefixes["early_recurrence_fraction"]
        * prefixes["early_candidate_count"]
        / opportunities,
        np.nan,
    )
    prefixes["early_immediate_repeat_per_transition"] = np.where(
        opportunities > 0,
        prefixes["early_immediate_repeat_fraction"]
        * prefixes["early_candidate_count"]
        / opportunities,
        np.nan,
    )
    metrics = [
        "early_candidate_count",
        "early_recurrence_per_transition",
        "early_immediate_repeat_per_transition",
        "early_churn",
        "early_invalid_fraction",
    ]
    rows: list[dict] = []
    for limit in PREFIX_LIMITS:
        eligible = prefixes[
            (prefixes["prefix_tokens"] == limit)
            & (prefixes["eligible_early_prefix"] == 1)
        ]
        for metric in metrics:
            paired = eligible.pivot_table(
                index=["trial_id", "task_id"],
                columns="naming",
                values=metric,
                aggfunc="first",
            ).dropna(subset=list(NAMINGS))
            graph = paired.groupby(level="trial_id").mean()
            difference = graph["names_naming"] - graph["random_naming"]
            low, high = bootstrap_mean_ci(
                difference,
                iterations=5_000,
                seed=stable_seed(SEED, "prefix_trajectory", limit, metric),
            )
            from scipy.stats import wilcoxon

            nonzero = difference[np.abs(difference) > 1e-12]
            p_value = (
                float(wilcoxon(nonzero, zero_method="wilcox").pvalue)
                if len(nonzero)
                else 1.0
            )
            rows.append(
                {
                    "prefix_tokens": limit,
                    "metric": metric,
                    "n_run_pairs": len(paired),
                    "n_graphs": len(graph),
                    "numeric_mean": graph["random_naming"].mean(),
                    "names_mean": graph["names_naming"].mean(),
                    "names_minus_numeric": difference.mean(),
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "wilcoxon_p": p_value,
                }
            )
    result = pd.DataFrame(rows)
    result["holm_p_across_prefixes_for_metric"] = np.nan
    for metric, indices in result.groupby("metric").groups.items():
        result.loc[indices, "holm_p_across_prefixes_for_metric"] = holm_adjust(
            result.loc[indices, "wilcoxon_p"]
        )
    return result


def prefix_context_size_sensitivity(
    prefixes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = prefixes[
        (prefixes["prefix_tokens"] == 1024)
        & (prefixes["eligible_early_prefix"] == 1)
    ].copy()
    opportunities = data["early_candidate_count"] - 1.0
    data["immediate_repeat_per_transition"] = np.where(
        opportunities > 0,
        data["early_immediate_repeat_fraction"]
        * data["early_candidate_count"]
        / opportunities,
        np.nan,
    )
    data = data.dropna(subset=["immediate_repeat_per_transition"]).copy()
    data["names"] = (data["naming"] == "names_naming").astype(int)
    data["prompt_tokens_within_naming_z"] = (
        data["prompt_tokens"]
        - data.groupby("naming")["prompt_tokens"].transform("mean")
    ) / data["prompt_tokens"].std()
    fitted = smf.ols(
        "immediate_repeat_per_transition ~ "
        "names * prompt_tokens_within_naming_z + "
        "C(grid_size) + depth_id + C(task_id)",
        data=data,
    ).fit(cov_type="cluster", cov_kwds={"groups": data["trial_id"]})
    terms = [
        "names",
        "prompt_tokens_within_naming_z",
        "names:prompt_tokens_within_naming_z",
    ]
    confidence = fitted.conf_int().loc[terms]
    model = pd.DataFrame(
        {
            "term": terms,
            "estimate": fitted.params[terms].to_numpy(),
            "ci_low": confidence[0].to_numpy(),
            "ci_high": confidence[1].to_numpy(),
            "cluster_robust_p": fitted.pvalues[terms].to_numpy(),
            "n_runs": len(data),
            "n_graphs": data["trial_id"].nunique(),
        }
    )

    paired = data.pivot_table(
        index=["trial_id", "task_id", "grid_size"],
        columns="naming",
        values="immediate_repeat_per_transition",
        aggfunc="first",
    ).dropna(subset=list(NAMINGS)).reset_index()
    paired["difference"] = (
        paired["names_naming"] - paired["random_naming"]
    )
    graph = (
        paired.groupby(["trial_id", "grid_size"], as_index=False)
        .agg(difference=("difference", "mean"))
    )
    graph["size_code"] = graph["grid_size"].map(
        {"X5Y5": 0, "X6Y6": 1, "X6Y8": 2}
    )
    trend = smf.ols("difference ~ size_code", data=graph).fit(cov_type="HC3")
    size = (
        graph.groupby("grid_size", as_index=False)
        .agg(
            n_graphs=("trial_id", "size"),
            names_minus_numeric=("difference", "mean"),
        )
    )
    size["linear_trend_per_size_step"] = trend.params["size_code"]
    size["linear_trend_ci_low"] = trend.conf_int().loc["size_code", 0]
    size["linear_trend_ci_high"] = trend.conf_int().loc["size_code", 1]
    size["linear_trend_p"] = trend.pvalues["size_code"]
    return model, size


def prediction_metrics(frame: pd.DataFrame) -> dict[str, float]:
    return {
        "reward_spearman": float(
            spearmanr(frame["reward"], frame["predicted_reward"]).statistic
        ),
        "reward_mae": float(
            mean_absolute_error(frame["reward"], frame["predicted_reward"])
        ),
        "severe_failure_auc": float(
            roc_auc_score(
                frame["severe_failure"], frame["predicted_severe_failure"]
            )
        ),
        "severe_failure_brier": float(
            brier_score_loss(
                frame["severe_failure"], frame["predicted_severe_failure"]
            )
        ),
    }


def oof_outcome_predictions(
    data: pd.DataFrame,
    fold_map: dict[str, int],
    numeric_features: list[str],
) -> pd.DataFrame:
    frame = data.copy()
    frame["task_id"] = frame["task_id"].astype(str)
    frame["fold"] = frame["trial_id"].map(fold_map)
    rows: list[pd.DataFrame] = []
    for fold in range(5):
        train = frame[frame["fold"] != fold]
        test = frame[frame["fold"] == fold].copy()
        reward_model = model_pipeline(
            BASE_CATEGORICAL,
            numeric_features,
            classification=False,
        )
        failure_model = model_pipeline(
            BASE_CATEGORICAL,
            numeric_features,
            classification=True,
        )
        reward_model.fit(train, train["reward"])
        failure_model.fit(train, train["severe_failure"])
        test["predicted_reward"] = reward_model.predict(test)
        test["predicted_severe_failure"] = failure_model.predict_proba(test)[:, 1]
        rows.append(test)
    return pd.concat(rows, ignore_index=True)


def outcome_prediction_experiment(
    prefixes: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_map = assign_stratified_folds(outcomes)
    baseline_features = [
        "depth_id",
        "prompt_tokens",
        "n_nodes",
        "optimal_path_length",
    ]
    trace_features = [
        "early_candidate_count",
        "early_recurrence_fraction",
        "early_immediate_repeat_fraction",
        "early_churn",
        "early_invalid_fraction",
        "early_sustained_loop",
        "early_impossibility_language",
    ]
    metric_rows: list[dict] = []
    prediction_rows: list[pd.DataFrame] = []
    for limit in PREFIX_LIMITS:
        data = prefixes[
            (prefixes["prefix_tokens"] == limit)
            & (prefixes["eligible_early_prefix"] == 1)
        ].copy()
        baseline = oof_outcome_predictions(data, fold_map, baseline_features)
        trace = oof_outcome_predictions(
            data,
            fold_map,
            baseline_features + trace_features,
        )
        for name, prediction in (("input_only", baseline), ("plus_early_trace", trace)):
            prediction = prediction.copy()
            prediction["feature_set"] = name
            prediction["prefix_tokens"] = limit
            prediction_rows.append(prediction)
            metric_rows.append(
                {
                    "prefix_tokens": limit,
                    "feature_set": name,
                    "n_runs": len(prediction),
                    "n_graphs": prediction["trial_id"].nunique(),
                    **prediction_metrics(prediction),
                }
            )
        uncertainty = prediction_gain_bootstrap(
            baseline,
            trace,
            seed=stable_seed(SEED, "early_prediction_bootstrap", limit),
        )
        metric_rows.append(
            {
                "prefix_tokens": limit,
                "feature_set": "early_trace_gain",
                "n_runs": len(data),
                "n_graphs": data["trial_id"].nunique(),
                "reward_spearman": (
                    prediction_metrics(trace)["reward_spearman"]
                    - prediction_metrics(baseline)["reward_spearman"]
                ),
                "reward_mae": (
                    prediction_metrics(baseline)["reward_mae"]
                    - prediction_metrics(trace)["reward_mae"]
                ),
                "severe_failure_auc": (
                    prediction_metrics(trace)["severe_failure_auc"]
                    - prediction_metrics(baseline)["severe_failure_auc"]
                ),
                "severe_failure_brier": (
                    prediction_metrics(baseline)["severe_failure_brier"]
                    - prediction_metrics(trace)["severe_failure_brier"]
                ),
                **uncertainty,
            }
        )
    return pd.DataFrame(metric_rows), pd.concat(prediction_rows, ignore_index=True)


def prediction_gain_bootstrap(
    baseline: pd.DataFrame,
    augmented: pd.DataFrame,
    *,
    seed: int,
    iterations: int = 2_000,
) -> dict[str, float]:
    keys = ["trial_id", "task_id", "naming"]
    left = baseline[
        keys
        + [
            "reward",
            "severe_failure",
            "predicted_reward",
            "predicted_severe_failure",
        ]
    ]
    right = augmented[
        keys + ["predicted_reward", "predicted_severe_failure"]
    ]
    merged = left.merge(
        right,
        on=keys,
        suffixes=("_baseline", "_augmented"),
        validate="one_to_one",
    )
    graph_ids = merged["trial_id"].unique()
    graph_indices = {
        graph: np.flatnonzero(merged["trial_id"].to_numpy() == graph)
        for graph in graph_ids
    }

    def gains(frame: pd.DataFrame) -> tuple[float, float]:
        reward = float(
            spearmanr(
                frame["reward"], frame["predicted_reward_augmented"]
            ).statistic
            - spearmanr(
                frame["reward"], frame["predicted_reward_baseline"]
            ).statistic
        )
        failure = float(
            roc_auc_score(
                frame["severe_failure"],
                frame["predicted_severe_failure_augmented"],
            )
            - roc_auc_score(
                frame["severe_failure"],
                frame["predicted_severe_failure_baseline"],
            )
        )
        return reward, failure

    rng = np.random.default_rng(seed)
    reward_samples: list[float] = []
    failure_samples: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(graph_ids, size=len(graph_ids), replace=True)
        indices = np.concatenate([graph_indices[graph] for graph in sampled])
        try:
            reward, failure = gains(merged.iloc[indices])
        except ValueError:
            continue
        reward_samples.append(reward)
        failure_samples.append(failure)
    reward_low, reward_high = np.quantile(reward_samples, [0.025, 0.975])
    failure_low, failure_high = np.quantile(failure_samples, [0.025, 0.975])
    return {
        "reward_spearman_ci_low": float(reward_low),
        "reward_spearman_ci_high": float(reward_high),
        "severe_failure_auc_ci_low": float(failure_low),
        "severe_failure_auc_ci_high": float(failure_high),
    }


def make_figure(
    trajectory: pd.DataFrame,
    cv: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0))

    selected = trajectory[
        trajectory["metric"] == "early_immediate_repeat_per_transition"
    ].sort_values("prefix_tokens")
    axes[0, 0].errorbar(
        selected["prefix_tokens"],
        selected["names_minus_numeric"],
        yerr=np.vstack(
            [
                selected["names_minus_numeric"] - selected["bootstrap_ci_low"],
                selected["bootstrap_ci_high"] - selected["names_minus_numeric"],
            ]
        ),
        marker="o",
        capsize=3,
        color="#6F4E7C",
    )
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_xlabel("Reasoning tokens observed")
    axes[0, 0].set_ylabel("Names − numeric immediate-repeat probability")
    axes[0, 0].set_title("A  Divergence within the early trace", loc="left")

    x = np.arange(len(SEQUENCE_FAMILIES))
    width = 0.34
    for offset, naming in ((-width / 2, "random_naming"), (width / 2, "names_naming")):
        display = (
            cv[cv["naming"] == naming]
            .set_index("family")
            .loc[list(SEQUENCE_FAMILIES)]
        )
        axes[0, 1].bar(
            x + offset,
            display["nll_per_event"],
            width,
            color=COLORS[naming],
            label=DISPLAY[naming],
        )
    axes[0, 1].set_xticks(x, ["Independent", "Markov", "Sticky HMM"])
    axes[0, 1].set_ylabel("Held-out negative log likelihood / event")
    axes[0, 1].set_title("B  Temporal model prediction", loc="left")
    axes[0, 1].legend(frameon=False)

    names = diagnostics[diagnostics["naming"] == "names_naming"].set_index("family")
    observed = names.iloc[0]["observed_sustained_recurrence"]
    axes[1, 0].axhline(observed, color="black", linestyle="--", label="Observed")
    axes[1, 0].bar(
        x,
        names.loc[list(SEQUENCE_FAMILIES), "predicted_sustained_recurrence"],
        color=[COLORS[family] for family in SEQUENCE_FAMILIES],
    )
    axes[1, 0].set_xticks(x, ["Independent", "Markov", "Sticky HMM"])
    axes[1, 0].set_ylabel("Sustained-recurrence probability")
    axes[1, 0].set_title("C  Same held-out trace lengths", loc="left")
    axes[1, 0].legend(frameon=False)

    symbolic = pd.read_csv(RESULTS / "sequential_symbolic_fits.csv")
    symbolic = symbolic[symbolic["condition"] == "names_naming"].set_index("family")
    observed_timeout = symbolic.iloc[0]["observed_no_path"]
    axes[1, 1].axhline(
        observed_timeout,
        color="black",
        linestyle="--",
        label="Observed",
    )
    axes[1, 1].bar(
        x,
        symbolic.loc[
            ["independent", "persistent", "runaway"], "predicted_no_path"
        ],
        color=[COLORS[family] for family in SEQUENCE_FAMILIES],
    )
    axes[1, 1].set_xticks(x, ["Independent", "Persistent", "Runaway"])
    axes[1, 1].set_ylabel("No-path probability")
    axes[1, 1].set_title("D  Fixed-search sequential simulation", loc="left")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "unified_process_models.pdf", bbox_inches="tight")
    fig.savefig(
        ROOT / "AAAI_CoT_Latex" / "Figures" / "cot_process_models.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        RESULTS / "unified_process_models.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def fmt_p(value: float) -> str:
    return "<.001" if value < 0.001 else f"{value:.3f}"


def write_report(
    trajectory: pd.DataFrame,
    cv: pd.DataFrame,
    diagnostics: pd.DataFrame,
    parameters: pd.DataFrame,
    prediction_metrics_frame: pd.DataFrame,
    context_model: pd.DataFrame,
    size_sensitivity: pd.DataFrame,
) -> None:
    immediate = trajectory[
        trajectory["metric"] == "early_immediate_repeat_per_transition"
    ].set_index("prefix_tokens")
    candidate_count = trajectory[
        trajectory["metric"] == "early_candidate_count"
    ].set_index("prefix_tokens")
    lines = [
        "# Unified held-out process comparison",
        "",
        "This analysis makes no language-model calls. It uses the real stored",
        "GPT-4.1 traces, graph-separated five-fold evaluation, and fixed-search",
        "symbolic paths. Candidate-sequence simulations hold each held-out",
        "trace's number of extracted candidates fixed.",
        "",
        "## 1. When the early trace diverges",
        "",
    ]
    for limit in PREFIX_LIMITS:
        row = immediate.loc[limit]
        count = candidate_count.loc[limit]
        lines.append(
            f"- {limit} tokens: immediate recurrence numeric "
            f"{row['numeric_mean']:.3f}, names {row['names_mean']:.3f}, "
            f"difference {row['names_minus_numeric']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, {row['bootstrap_ci_high']:+.3f}], "
            f"Holm p={fmt_p(row['holm_p_across_prefixes_for_metric'])}; "
            f"candidate-count difference {count['names_minus_numeric']:+.2f}."
        )
    lines.extend(
        [
            "",
        "The transition-normalized comparison excludes the first candidate,",
        "which cannot repeat, and requires at least two candidates in both paired",
        "traces. The reliable representation difference emerges by 768 tokens",
        "and persists at 1,024 tokens. Eligibility also requires at least 256",
            "later tokens, so every prefix precedes the analyzed remainder.",
            "",
            "### Context length and graph size",
            "",
        "",
        "## 2. Held-out temporal model comparison",
            "",
        ]
    )
    context = context_model.set_index("term")
    names_context = context.loc["names"]
    prompt_context = context.loc["prompt_tokens_within_naming_z"]
    prompt_interaction = context.loc[
        "names:prompt_tokens_within_naming_z"
    ]
    size_text = ", ".join(
        f"{row.grid_size} {row.names_minus_numeric:+.3f}"
        for row in size_sensitivity.itertuples()
    )
    context_lines = [
        f"At 1,024 tokens, the adjusted names difference in immediate-repeat "
        f"probability is {names_context['estimate']:+.3f} (95% CI "
        f"[{names_context['ci_low']:+.3f}, {names_context['ci_high']:+.3f}], "
        f"cluster-robust p={fmt_p(names_context['cluster_robust_p'])}) after "
        "controlling graph size, depth, task wording, and within-representation "
        "prompt-token length.",
        f"Within-representation prompt length is not reliable "
        f"({prompt_context['estimate']:+.3f}, p="
        f"{fmt_p(prompt_context['cluster_robust_p'])}), nor is its interaction "
        f"with names (p={fmt_p(prompt_interaction['cluster_robust_p'])}).",
        f"The descriptive names-minus-numeric gaps by grid size are {size_text}; "
        f"the linear increase is not reliable (p="
        f"{fmt_p(size_sensitivity['linear_trend_p'].iloc[0])}).",
        "",
    ]
    insertion = lines.index("## 2. Held-out temporal model comparison")
    lines[insertion:insertion] = context_lines
    diagnostic_index = diagnostics.set_index(["naming", "family"])
    cv_index = cv.set_index(["naming", "family"])
    for naming in NAMINGS:
        lines.append(f"### {DISPLAY[naming]}")
        lines.append("")
        for family in SEQUENCE_FAMILIES:
            score = cv_index.loc[(naming, family)]
            diagnostic = diagnostic_index.loc[(naming, family)]
            delta = diagnostic["nll_improvement_vs_independent"]
            low = diagnostic["bootstrap_ci_low"]
            high = diagnostic["bootstrap_ci_high"]
            lines.append(
                f"- {DISPLAY[family]}: held-out NLL/event "
                f"{score['nll_per_event']:.4f}; improvement over independent "
                f"{delta:+.4f} [{low:+.4f}, {high:+.4f}]; predicted sustained "
                f"recurrence {diagnostic['predicted_sustained_recurrence']:.3f} "
                f"versus observed {diagnostic['observed_sustained_recurrence']:.3f}; "
                f"predicted escape {diagnostic['predicted_escape_after_sustained']:.3f} "
                f"versus observed {diagnostic['observed_escape_after_sustained']:.3f}."
            )
            if family == "sticky_hmm":
                lines.append(
                    f"  Its held-out NLL improvement over the one-step Markov "
                    f"model is {diagnostic['nll_improvement_vs_markov']:+.4f} "
                    f"[{diagnostic['markov_bootstrap_ci_low']:+.4f}, "
                    f"{diagnostic['markov_bootstrap_ci_high']:+.4f}]."
                )
        hmm = parameters[
            (parameters["naming"] == naming)
            & (parameters["family"] == "sticky_hmm")
        ]
        lines.append(
            f"The sticky-state fold estimates average p(normal repeat)="
            f"{hmm['p_normal'].mean():.3f}, p(sticky repeat)="
            f"{hmm['p_sticky'].mean():.3f}, entry={hmm['enter'].mean():.3f}, "
            f"exit={hmm['exit'].mean():.3f}."
        )
        lines.append("")

    lines.extend(
        [
            "## 3. Does the early trace predict the later outcome?",
            "",
            "Input-only models include representation, grid size, depth, task",
            "wording, exact prompt-token count, node count, and A* path length.",
            "The augmented models add candidate count, recurrence, immediate",
            "repetition, churn, invalid candidates, sustained recurrence, and",
            "impossibility language from the prefix. All results are graph-held-out.",
            "These tests concern later reward and severe failure among substantive",
            "responses; the failed 20,000-token traces have no stored prefix.",
            "Eligibility conditions on the trace continuing for 256 additional",
            "tokens, so these are within-substantive-trace prediction tests.",
            "",
        ]
    )
    gains = prediction_metrics_frame[
        prediction_metrics_frame["feature_set"] == "early_trace_gain"
    ].set_index("prefix_tokens")
    for limit in PREFIX_LIMITS:
        row = gains.loc[limit]
        lines.append(
            f"- {limit} tokens: reward-rank gain {row['reward_spearman']:+.3f} "
            f"[{row['reward_spearman_ci_low']:+.3f}, "
            f"{row['reward_spearman_ci_high']:+.3f}]; severe-failure AUC gain "
            f"{row['severe_failure_auc']:+.3f} "
            f"[{row['severe_failure_auc_ci_low']:+.3f}, "
            f"{row['severe_failure_auc_ci_high']:+.3f}]; "
            f"reward-MAE improvement {row['reward_mae']:+.3f}; "
            f"Brier improvement {row['severe_failure_brier']:+.3f}; "
            f"n={int(row['n_runs'])} runs."
        )

    symbolic = pd.read_csv(RESULTS / "sequential_symbolic_fits.csv")
    names_symbolic = symbolic[
        symbolic["condition"] == "names_naming"
    ].set_index("family")
    lines.extend(
        [
            "",
            "## 4. Relation to the fixed-search symbolic simulations",
            "",
            "The held-out sequence models test temporal ordering among completed",
            "traces. The fixed-search symbolic models ask whether the same process",
            "families can also produce the no-path tail. Their names predictions are:",
            "",
        ]
    )
    for family in ["independent", "persistent", "runaway"]:
        row = names_symbolic.loc[family]
        lines.append(
            f"- {family}: no path {row['predicted_no_path']:.3f}, "
            f"reward {row['predicted_reward']:.3f}, success "
            f"{row['predicted_success']:.3f}."
        )
    lines.extend(
        [
            "",
            "Independent and ordinary persistent processes cannot generate the",
            "observed 11.1% no-path mass while preserving completed-trace",
            "recurrence. A separate near-absorbing state approaches the timeout",
            "rate, but its poor reward/success fit prevents treating it as an",
            "identified LLM mechanism.",
            "",
            "## Interpretation",
            "",
            "The combined evidence is inconsistent with a single explanation in",
            "terms of input length or independent step noise. Names prompts are",
            "shorter in model tokens, while graph size raises collapse risk.",
            "Within substantive traces the representation difference accumulates",
            "during generation, temporal-history models predict unseen candidate",
            "sequences better than independent noise, and early visible dynamics",
            "carry limited but nonzero information about later failure. Names",
            "therefore appear to raise entry into a generic sticky sequential state.",
            "The 11% censored tail additionally requires a qualitatively more",
            "persistent runaway regime in the tested model class.",
            "",
            "The initial trigger remains unidentified. Arbitrary binding difficulty,",
            "attention over label-conditioned serialization, and other latent",
            "processes can all increase entry into the observed state. Because the",
            "100 historical partial traces were discarded, looping inside those",
            "specific failures remains an inference rather than a direct observation.",
            "All trace conclusions are additionally limited to explicit",
            "arrow-delimited candidate paths recognized by the extractor.",
            "Consistently, dynamics in other prompt variants add essentially no",
            "held-out prediction of which individual names attempt will hit the",
            "length limit (AUC gain .009, 95% CI [-.021,.038]).",
        ]
    )
    (RESULTS / "unified_process_models_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer-file",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "resources" / "o200k_base.tiktoken",
    )
    parser.add_argument(
        "--reuse-derived",
        action="store_true",
        help="Reuse saved sequence fits and prefix extraction for fast reporting.",
    )
    args = parser.parse_args()

    outcomes = load_run_outcomes(ROOT)
    if args.reuse_derived:
        runs = pd.read_csv(RESULTS / "unified_sequence_oof.csv")
        parameters = pd.read_csv(RESULTS / "unified_sequence_parameters.csv")
        cv = pd.read_csv(RESULTS / "unified_sequence_cv.csv")
        diagnostics = pd.read_csv(RESULTS / "unified_sequence_diagnostics.csv")
        diagnostics = diagnostics.drop(
            columns=[
                column
                for column in diagnostics.columns
                if column.startswith("nll_improvement_")
                or column.startswith("bootstrap_ci_")
                or column.startswith("markov_bootstrap_")
            ]
        ).merge(
            sequence_nll_bootstrap(runs),
            on=["naming", "family"],
            how="left",
            validate="one_to_one",
        )
        prefixes = pd.read_csv(RESULTS / "unified_prefix_features.csv")
        sequences = None
    else:
        events = pd.read_csv(RESULTS / "temporal_candidate_events.csv")
        sequences = candidate_sequences(events, outcomes)
        runs, parameters, cv, diagnostics = cross_validated_sequence_models(
            sequences, outcomes
        )
        tokenizer = build_tokenizer(args.tokenizer_file)
        prefixes = build_prefixes(outcomes, tokenizer)
    trajectory = paired_prefix_trajectory(prefixes)
    context_model, size_sensitivity = prefix_context_size_sensitivity(prefixes)
    prediction_metrics_frame, predictions = outcome_prediction_experiment(
        prefixes, outcomes
    )

    if sequences is not None:
        sequences.drop(columns=["sequence"]).to_csv(
            RESULTS / "unified_sequence_runs.csv",
            index=False,
        )
    runs.to_csv(RESULTS / "unified_sequence_oof.csv", index=False)
    parameters.to_csv(RESULTS / "unified_sequence_parameters.csv", index=False)
    cv.to_csv(RESULTS / "unified_sequence_cv.csv", index=False)
    diagnostics.to_csv(
        RESULTS / "unified_sequence_diagnostics.csv",
        index=False,
    )
    prefixes.to_csv(RESULTS / "unified_prefix_features.csv", index=False)
    trajectory.to_csv(RESULTS / "unified_prefix_trajectory.csv", index=False)
    context_model.to_csv(
        RESULTS / "unified_prefix_context_model.csv",
        index=False,
    )
    size_sensitivity.to_csv(
        RESULTS / "unified_prefix_size_sensitivity.csv",
        index=False,
    )
    prediction_metrics_frame.to_csv(
        RESULTS / "unified_early_prediction_metrics.csv",
        index=False,
    )
    predictions.to_csv(
        RESULTS / "unified_early_prediction_oof.csv",
        index=False,
    )
    make_figure(trajectory, cv, diagnostics)
    write_report(
        trajectory,
        cv,
        diagnostics,
        parameters,
        prediction_metrics_frame,
        context_model,
        size_sensitivity,
    )
    print(f"Wrote unified process comparison to {RESULTS}")


if __name__ == "__main__":
    main()
