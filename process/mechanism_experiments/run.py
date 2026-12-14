"""Mechanism-focused analyses for representation-dependent CoT planning.

This script implements two analyses reported in the paper:

1. Early-plan continuity
   Extract the first substantive arrow-delimited candidate path from each
   GPT-4.1 CoT trace, map numeric and name labels back to graph coordinates,
   and measure how much of that candidate survives in the emitted path.

2. Fixed-search corruption controls
   Hold A* search paths fixed and add representation-specific corruption after
   search. Three corruption locations are compared. Their parameters are fit
   only to aggregate reward/success rates on training graphs, then evaluated
   on held-out graphs. This is a model check, not a claim that any corruption
   process is the LLM's true mechanism.

Run from the repository root:

    .venv/bin/python analysis/mechanism_experiments/run.py

Outputs are written to ``analysis/mechanism_experiments/results``.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import platform
from pathlib import Path
import re
import sys
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


SEED = 20_260_723
NAMINGS = ("random_naming", "names_naming")
DISPLAY_NAMES = {
    "random_naming": "Numeric",
    "names_naming": "Names",
}
MECHANISMS = ("truncate", "label_substitution", "neighbor_diversion")


@dataclass(frozen=True)
class GraphData:
    trial_id: str
    path: tuple[int, ...]
    rewards: frozenset[int]
    nodes: tuple[int, ...]
    adjacency: dict[int, tuple[int, ...]]
    grid_size: str
    depth_id: int


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def locate_repo_root() -> Path:
    here = Path(__file__).resolve()
    root = here.parent.parent.parent
    required = root / "experiment" / "task" / "thinkahead_maps"
    if not required.exists():
        raise FileNotFoundError(f"Repository root could not be located from {here}")
    return root


def load_map_json(root: Path, trial_id: str, naming: str) -> dict:
    path = (
        root
        / "experiment"
        / "task"
        / "thinkahead_maps"
        / "exp_maps"
        / naming
        / f"{trial_id}.json"
    )
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def label_to_coordinate(map_json: dict) -> dict[str, tuple[int, int]]:
    return {
        str(node["ID"]): (int(node["X"]), int(node["Y"]))
        for node in map_json["nodes"]
    }


def coordinate_edges(
    map_json: dict, labels: dict[str, tuple[int, int]]
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for edge in map_json["links"]:
        source = labels[str(edge["SOURCE"])]
        target = labels[str(edge["TARGET"])]
        edges.add((source, target))
        edges.add((target, source))
    return edges


def parse_emitted_path(
    value: object, labels: dict[str, tuple[int, int]]
) -> list[tuple[int, int]]:
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    return [labels[str(item)] for item in parsed if str(item) in labels]


@lru_cache(maxsize=None)
def candidate_pattern(label_tuple: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern]:
    alternatives = "|".join(
        re.escape(label) for label in sorted(label_tuple, key=len, reverse=True)
    )
    atom = rf"(?:{alternatives})"
    pattern = re.compile(
        rf"(?P<sequence>{atom}(?:\s*(?:→|->|—>|⟶)\s*{atom})+)"
    )
    return pattern, re.compile(atom)


def first_candidate_path(
    reasoning: str,
    labels: dict[str, tuple[int, int]],
) -> tuple[list[tuple[int, int]], float]:
    """Return the first arrow-delimited path with >=3 distinct graph nodes."""

    pattern, atom_pattern = candidate_pattern(tuple(sorted(labels)))
    for match in pattern.finditer(reasoning):
        tokens = atom_pattern.findall(match.group("sequence"))
        if len(tokens) >= 3 and len(set(tokens)) >= 3:
            position = match.start() / max(1, len(reasoning))
            return [labels[token] for token in tokens], position
    return [], math.nan


def lcs_length(left: list[object], right: list[object]) -> int:
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for column, right_item in enumerate(right, start=1):
            if left_item == right_item:
                current.append(previous[column - 1] + 1)
            else:
                current.append(max(previous[column], current[-1]))
        previous = current
    return previous[-1]


def load_run_outcomes(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    base = (
        root
        / "results"
        / "gpt-4.1-2025-04-14"
        / "CoTStrategy"
    )
    for naming in NAMINGS:
        condition_dir = base / naming / "sorted_nodes_sorted_edges" / "ids"
        for analysis_path in sorted(
            condition_dir.glob("*/path_analysis_results.csv"),
            key=lambda path: int(path.parent.name),
        ):
            task_id = analysis_path.parent.name
            raw_path = analysis_path.parent / "results.csv"
            analysis = pd.read_csv(analysis_path)
            raw = pd.read_csv(raw_path)
            raw = raw.rename(columns={"trialID": "TrialID"})
            raw_columns = ["TrialID", "path", "reasoning"]
            if "finish_reason" in raw:
                raw_columns.append("finish_reason")
            merged = analysis.merge(
                raw[raw_columns],
                on="TrialID",
                how="left",
                validate="one_to_one",
            )
            for _, record in merged.iterrows():
                rows.append(
                    {
                        "trial_id": record["TrialID"],
                        "task_id": task_id,
                        "naming": naming,
                        "reward": float(
                            record[
                                "percentage_total_rewards_collected_in_valid_segment"
                            ]
                        )
                        / 100.0,
                        "success": float(bool(record["task_completed_successfully"])),
                        "unusable": float(bool(record["invalid_path_format"])),
                        "path": record.get("path"),
                        "reasoning": record.get("reasoning"),
                        "finish_reason": record.get("finish_reason", np.nan),
                        "grid_size": record["grid_size"],
                        "depth_id": int(record["depth_id"]),
                    }
                )
    outcomes = pd.DataFrame(rows)
    if len(outcomes) != 1_786:
        raise ValueError(f"Expected 1,786 stored runs; found {len(outcomes):,}")
    return outcomes


def build_continuity_table(root: Path, outcomes: pd.DataFrame) -> pd.DataFrame:
    map_cache: dict[tuple[str, str], tuple[dict, dict, set]] = {}
    rows: list[dict] = []
    substantive = outcomes.dropna(subset=["reasoning", "path"])
    for _, run in substantive.iterrows():
        key = (run["trial_id"], run["naming"])
        if key not in map_cache:
            map_json = load_map_json(root, *key)
            labels = label_to_coordinate(map_json)
            map_cache[key] = (
                map_json,
                labels,
                coordinate_edges(map_json, labels),
            )
        _, labels, graph_edges = map_cache[key]
        candidate, relative_position = first_candidate_path(
            str(run["reasoning"]), labels
        )
        emitted = parse_emitted_path(run["path"], labels)
        if len(candidate) < 3 or len(emitted) < 2:
            continue

        candidate_edges = list(zip(candidate, candidate[1:]))
        emitted_edges = set(zip(emitted, emitted[1:]))
        shared_edges = sum(edge in emitted_edges for edge in candidate_edges)
        candidate_is_valid = all(edge in graph_edges for edge in candidate_edges)

        rows.append(
            {
                "trial_id": run["trial_id"],
                "task_id": run["task_id"],
                "naming": run["naming"],
                "candidate_position": relative_position,
                "candidate_length": len(candidate),
                "emitted_length": len(emitted),
                "candidate_valid": candidate_is_valid,
                "lcs_retention": lcs_length(candidate, emitted) / len(candidate),
                "edge_retention": shared_edges / len(candidate_edges),
                "exact_contiguous": float(
                    any(
                        emitted[index : index + len(candidate)] == candidate
                        for index in range(
                            max(0, len(emitted) - len(candidate) + 1)
                        )
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_mean_ci(
    values: pd.Series, *, iterations: int = 20_000, seed: int = SEED
) -> tuple[float, float]:
    data = values.dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(iterations, len(data)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Holm-adjust p-values without adding another analysis dependency."""

    values = np.asarray(list(p_values), dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running_max = 0.0
    family_size = len(values)
    for rank, original_index in enumerate(order):
        candidate = (family_size - rank) * values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(1.0, running_max)
    return adjusted


def add_continuity_multiplicity(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    """Correct the three alternative continuity operationalizations."""

    summary = summary.copy()
    summary["holm_p_continuity_family"] = np.nan
    family = ["lcs_retention", "edge_retention", "exact_contiguous"]
    family_mask = summary["metric"].isin(family)
    summary.loc[family_mask, "holm_p_continuity_family"] = holm_adjust(
        summary.loc[family_mask, "wilcoxon_p"]
    )
    return summary


def continuity_statistics(
    continuity: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired = continuity.pivot(
        index=["trial_id", "task_id"],
        columns="naming",
        values=[
            "lcs_retention",
            "edge_retention",
            "exact_contiguous",
            "candidate_position",
            "candidate_length",
            "emitted_length",
        ],
    ).dropna()

    graph_rows: list[dict] = []
    for trial_id, graph_runs in paired.groupby(level="trial_id"):
        row: dict[str, object] = {"trial_id": trial_id}
        for metric in paired.columns.levels[0]:
            for naming in NAMINGS:
                row[f"{metric}_{naming}"] = float(
                    graph_runs[(metric, naming)].mean()
                )
            row[f"{metric}_difference"] = (
                row[f"{metric}_names_naming"]
                - row[f"{metric}_random_naming"]
            )
        graph_rows.append(row)
    graph_level = pd.DataFrame(graph_rows)

    summary_rows: list[dict] = []
    for metric in paired.columns.levels[0]:
        difference = graph_level[f"{metric}_difference"]
        low, high = bootstrap_mean_ci(
            difference, seed=stable_seed(SEED, metric)
        )
        test = wilcoxon(difference, zero_method="wilcox", alternative="two-sided")
        summary_rows.append(
            {
                "metric": metric,
                "n_run_pairs": len(paired),
                "n_graphs": len(graph_level),
                "numeric_mean": graph_level[
                    f"{metric}_random_naming"
                ].mean(),
                "names_mean": graph_level[f"{metric}_names_naming"].mean(),
                "names_minus_numeric": difference.mean(),
                "bootstrap_ci_low": low,
                "bootstrap_ci_high": high,
                "wilcoxon_p": float(test.pvalue),
            }
        )

    valid = continuity[continuity["candidate_valid"]]
    valid_paired = valid.pivot(
        index=["trial_id", "task_id"],
        columns="naming",
        values="lcs_retention",
    ).dropna()
    valid_graph = valid_paired.groupby(level="trial_id").mean()
    valid_difference = (
        valid_graph["names_naming"] - valid_graph["random_naming"]
    )
    valid_low, valid_high = bootstrap_mean_ci(
        valid_difference, seed=stable_seed(SEED, "valid_only")
    )
    valid_test = wilcoxon(valid_difference, zero_method="wilcox")
    summary_rows.append(
        {
            "metric": "lcs_retention_valid_candidates_only",
            "n_run_pairs": len(valid_paired),
            "n_graphs": len(valid_graph),
            "numeric_mean": valid_graph["random_naming"].mean(),
            "names_mean": valid_graph["names_naming"].mean(),
            "names_minus_numeric": valid_difference.mean(),
            "bootstrap_ci_low": valid_low,
            "bootstrap_ci_high": valid_high,
            "wilcoxon_p": float(valid_test.pvalue),
        }
    )
    return graph_level, add_continuity_multiplicity(pd.DataFrame(summary_rows))


def load_fixed_search_graphs(root: Path) -> list[GraphData]:
    results = pd.read_csv(
        root / "results" / "search_algorithms" / "astar_farthest" / "results.csv"
    )
    graphs: list[GraphData] = []
    for _, row in results.iterrows():
        trial_id = row["trialID"]
        map_json = load_map_json(root, trial_id, "original_naming")
        adjacency: dict[int, list[int]] = {
            int(node["ID"]): [] for node in map_json["nodes"]
        }
        for edge in map_json["links"]:
            source, target = int(edge["SOURCE"]), int(edge["TARGET"])
            adjacency[source].append(target)
            adjacency[target].append(source)
        graphs.append(
            GraphData(
                trial_id=trial_id,
                path=tuple(int(node) for node in ast.literal_eval(row["path"])),
                rewards=frozenset(int(node) for node in map_json["reward_node_ids"]),
                nodes=tuple(sorted(adjacency)),
                adjacency={
                    node: tuple(sorted(neighbors))
                    for node, neighbors in adjacency.items()
                },
                grid_size=str(row["grid_size"]),
                depth_id=int(map_json["DEPTH_ID"]),
            )
        )
    if len(graphs) != 90 or not all(
        graph.rewards.issubset(graph.path) for graph in graphs
    ):
        raise ValueError("Fixed A* paths must solve each of the 90 graphs")
    return graphs


def assess_corrupted_path(graph: GraphData, path: list[int]) -> tuple[float, float]:
    if not path or path[0] != graph.path[0]:
        return 0.0, 0.0
    valid = [path[0]]
    visited = {path[0]}
    for node in path[1:]:
        if node in visited or node not in graph.adjacency[valid[-1]]:
            break
        valid.append(node)
        visited.add(node)
    collected = len(graph.rewards.intersection(valid))
    reward = collected / len(graph.rewards)
    success = float(collected == len(graph.rewards))
    return reward, success


def corrupt_path(
    graph: GraphData,
    mechanism: str,
    step_probability: float,
    force_final_corruption: bool,
    rng: np.random.Generator,
) -> list[int]:
    """Corrupt an already-computed path without changing the search process."""

    emitted = [graph.path[0]]
    remaining_rewards = set(graph.rewards)
    remaining_rewards.discard(graph.path[0])
    for intended in graph.path[1:]:
        is_final_reward = intended in remaining_rewards and len(remaining_rewards) == 1
        corrupt = rng.random() < step_probability
        if force_final_corruption and is_final_reward:
            corrupt = True

        if mechanism == "truncate":
            if corrupt:
                break
            chosen = intended
        elif mechanism == "label_substitution":
            if corrupt:
                alternatives = [node for node in graph.nodes if node != intended]
                chosen = int(rng.choice(alternatives))
            else:
                chosen = intended
        elif mechanism == "neighbor_diversion":
            if corrupt:
                alternatives = [
                    node
                    for node in graph.adjacency.get(emitted[-1], ())
                    if node != intended and node not in emitted
                ]
                chosen = (
                    int(rng.choice(alternatives)) if alternatives else intended
                )
            else:
                chosen = intended
        else:
            raise ValueError(f"Unknown mechanism: {mechanism}")

        emitted.append(chosen)
        if intended in remaining_rewards:
            remaining_rewards.remove(intended)
    return emitted


def simulate_corruptions(
    graphs: list[GraphData],
    *,
    probabilities: np.ndarray,
    repetitions: int,
    checkpoint_dir: Path | None = None,
) -> pd.DataFrame:
    all_frames: list[pd.DataFrame] = []
    for mechanism in MECHANISMS:
        checkpoint_path: Path | None = None
        rows: list[dict] = []
        completed_trials: set[str] = set()
        expected_rows_per_trial = len(probabilities) * 2
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = (
                checkpoint_dir
                / f"{mechanism}_reps-{repetitions}_grid-{len(probabilities)}.csv"
            )
            if checkpoint_path.exists():
                checkpoint = pd.read_csv(checkpoint_path)
                counts = checkpoint.groupby("trial_id").size()
                completed_trials = set(
                    counts[counts == expected_rows_per_trial].index
                )
                checkpoint = checkpoint[
                    checkpoint["trial_id"].isin(completed_trials)
                ]
                rows = checkpoint.to_dict("records")
                print(
                    f"  {mechanism}: resuming after "
                    f"{len(completed_trials)}/{len(graphs)} graphs",
                    flush=True,
                )

        for graph_index, graph in enumerate(graphs):
            if graph.trial_id in completed_trials:
                continue
            graph_rows: list[dict] = []
            for probability in probabilities:
                for force_final in (False, True):
                    rewards = np.empty(repetitions, dtype=float)
                    successes = np.empty(repetitions, dtype=float)
                    rng = np.random.default_rng(
                        stable_seed(
                            SEED,
                            mechanism,
                            graph.trial_id,
                            f"{probability:.8f}",
                            force_final,
                        )
                    )
                    for repetition in range(repetitions):
                        path = corrupt_path(
                            graph,
                            mechanism,
                            float(probability),
                            force_final,
                            rng,
                        )
                        rewards[repetition], successes[repetition] = (
                            assess_corrupted_path(graph, path)
                        )
                    graph_rows.append(
                        {
                            "trial_id": graph.trial_id,
                            "grid_size": graph.grid_size,
                            "depth_id": graph.depth_id,
                            "mechanism": mechanism,
                            "step_probability": float(probability),
                            "force_final_corruption": float(force_final),
                            "reward": rewards.mean(),
                            "success": successes.mean(),
                        }
                    )
            rows.extend(graph_rows)
            if checkpoint_path is not None:
                checkpoint_frame = pd.DataFrame(rows)
                temporary_path = checkpoint_path.with_suffix(".tmp")
                checkpoint_frame.to_csv(temporary_path, index=False)
                temporary_path.replace(checkpoint_path)
            print(
                f"  {mechanism}: graph {graph_index + 1}/{len(graphs)}",
                flush=True,
            )
        all_frames.append(pd.DataFrame(rows))
    return pd.concat(all_frames, ignore_index=True)


def assign_stratified_folds(
    outcomes: pd.DataFrame, folds: int = 5
) -> dict[str, int]:
    metadata = outcomes[["trial_id", "grid_size", "depth_id"]].drop_duplicates()
    assignments: dict[str, int] = {}
    for stratum, group in metadata.groupby(["grid_size", "depth_id"]):
        trial_ids = group["trial_id"].tolist()
        rng = np.random.default_rng(stable_seed(SEED, *stratum))
        rng.shuffle(trial_ids)
        for index, trial_id in enumerate(trial_ids):
            assignments[trial_id] = index % folds
    if len(assignments) != 90:
        raise ValueError("Every graph must receive exactly one fold")
    return assignments


def interpolate_final_corruption(
    simulations: pd.DataFrame, final_probability: float
) -> pd.DataFrame:
    wide = simulations.pivot(
        index=[
            "trial_id",
            "grid_size",
            "depth_id",
            "mechanism",
            "step_probability",
        ],
        columns="force_final_corruption",
        values=["reward", "success"],
    )
    interpolated = wide.xs(0.0, axis=1, level=1) * (1.0 - final_probability)
    interpolated += wide.xs(1.0, axis=1, level=1) * final_probability
    return interpolated.reset_index()


def fit_corruption_parameters(
    simulations: pd.DataFrame,
    observed_graphs: pd.DataFrame,
    training_trials: set[str],
    final_grid: np.ndarray,
) -> dict[str, float]:
    train_observed = observed_graphs[
        observed_graphs["trial_id"].isin(training_trials)
    ]
    target_reward = float(train_observed["reward"].mean())
    target_success = float(train_observed["success"].mean())
    unusable_probability = float(train_observed["unusable"].mean())
    usable_scale = 1.0 - unusable_probability

    train_simulations = simulations[
        simulations["trial_id"].isin(training_trials)
    ]
    best: dict[str, float] | None = None
    for final_probability in final_grid:
        predictions = interpolate_final_corruption(
            train_simulations, float(final_probability)
        )
        aggregate = predictions.groupby("step_probability")[
            ["reward", "success"]
        ].mean()
        aggregate *= usable_scale
        losses = (
            (aggregate["reward"] - target_reward) ** 2
            + (aggregate["success"] - target_success) ** 2
        )
        step_probability = float(losses.idxmin())
        loss = float(losses.loc[step_probability])
        if best is None or loss < best["loss"]:
            best = {
                "step_probability": step_probability,
                "final_probability": float(final_probability),
                "unusable_probability": unusable_probability,
                "target_reward": target_reward,
                "target_success": target_success,
                "loss": loss,
            }
    assert best is not None
    return best


def predict_with_parameters(
    simulations: pd.DataFrame,
    parameters: dict[str, float],
    trials: set[str],
) -> pd.DataFrame:
    selected = simulations[
        (simulations["trial_id"].isin(trials))
        & (
            np.isclose(
                simulations["step_probability"],
                parameters["step_probability"],
            )
        )
    ]
    predictions = interpolate_final_corruption(
        selected, parameters["final_probability"]
    )
    usable_scale = 1.0 - parameters["unusable_probability"]
    predictions["predicted_reward"] = predictions["reward"] * usable_scale
    predictions["predicted_success"] = predictions["success"] * usable_scale
    predictions["predicted_unusable"] = parameters["unusable_probability"]
    return predictions[
        [
            "trial_id",
            "predicted_reward",
            "predicted_success",
            "predicted_unusable",
        ]
    ]


def auc_from_scores(labels: pd.Series, scores: pd.Series) -> float:
    positive = scores[labels.astype(bool)].to_numpy()
    negative = scores[~labels.astype(bool)].to_numpy()
    if len(positive) == 0 or len(negative) == 0:
        return math.nan
    comparisons = (
        (positive[:, None] > negative[None, :]).mean()
        + 0.5 * (positive[:, None] == negative[None, :]).mean()
    )
    return float(comparisons)


def safe_spearman(left: Iterable[float], right: Iterable[float]) -> tuple[float, float]:
    result = spearmanr(left, right)
    return float(result.statistic), float(result.pvalue)


def cross_validate_corruption_models(
    simulations: pd.DataFrame,
    outcomes: pd.DataFrame,
    final_grid: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    graph_observed = (
        outcomes.groupby(["trial_id", "naming"], as_index=False)
        .agg(
            reward=("reward", "mean"),
            success=("success", "mean"),
            unusable=("unusable", "mean"),
            grid_size=("grid_size", "first"),
            depth_id=("depth_id", "first"),
            n_runs=("reward", "size"),
        )
    )
    assignments = assign_stratified_folds(outcomes)
    all_trials = set(assignments)
    prediction_rows: list[pd.DataFrame] = []
    parameter_rows: list[dict] = []

    for mechanism in MECHANISMS:
        mechanism_simulations = simulations[
            simulations["mechanism"] == mechanism
        ]
        for naming in NAMINGS:
            naming_observed = graph_observed[
                graph_observed["naming"] == naming
            ]
            for fold in range(5):
                test_trials = {
                    trial_id
                    for trial_id, assigned_fold in assignments.items()
                    if assigned_fold == fold
                }
                train_trials = all_trials - test_trials
                parameters = fit_corruption_parameters(
                    mechanism_simulations,
                    naming_observed,
                    train_trials,
                    final_grid,
                )
                predicted = predict_with_parameters(
                    mechanism_simulations,
                    parameters,
                    test_trials,
                )
                predicted["mechanism"] = mechanism
                predicted["naming"] = naming
                predicted["fold"] = fold
                prediction_rows.append(predicted)
                parameter_rows.append(
                    {
                        "mechanism": mechanism,
                        "naming": naming,
                        "fold": fold,
                        **parameters,
                    }
                )

    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions = predictions.merge(
        graph_observed,
        on=["trial_id", "naming"],
        validate="many_to_one",
    )

    metric_rows: list[dict] = []
    for (mechanism, naming), group in predictions.groupby(
        ["mechanism", "naming"]
    ):
        group = group.copy()
        reward_rho, reward_p = safe_spearman(
            group["predicted_reward"], group["reward"]
        )
        success_rho, success_p = safe_spearman(
            group["predicted_success"], group["success"]
        )
        hard_threshold = group["reward"].quantile(0.25)
        hard_graph = group["reward"] <= hard_threshold
        hard_auc = auc_from_scores(hard_graph, -group["predicted_reward"])
        for column in ("predicted_reward", "reward"):
            group[f"{column}_within_stratum"] = group[column] - group.groupby(
                ["grid_size", "depth_id"]
            )[column].transform("mean")
        within_stratum_rho, within_stratum_p = safe_spearman(
            group["predicted_reward_within_stratum"],
            group["reward_within_stratum"],
        )
        metric_rows.append(
            {
                "mechanism": mechanism,
                "naming": naming,
                "n_graphs": len(group),
                "reward_spearman_rho": reward_rho,
                "reward_spearman_p": reward_p,
                "within_stratum_reward_rho": within_stratum_rho,
                "within_stratum_reward_p": within_stratum_p,
                "success_spearman_rho": success_rho,
                "success_spearman_p": success_p,
                "hard_graph_auc": hard_auc,
                "reward_mae": np.mean(
                    np.abs(group["predicted_reward"] - group["reward"])
                ),
                "success_mae": np.mean(
                    np.abs(group["predicted_success"] - group["success"])
                ),
            }
        )
    return predictions, pd.DataFrame(parameter_rows), pd.DataFrame(metric_rows)


def llm_profile_reliability(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Split prompt variants to estimate graph-profile reproducibility."""

    rows: list[dict] = []
    data = outcomes.copy()
    data["task_number"] = data["task_id"].astype(int)
    splits = {
        "first_five_vs_last_five": data["task_number"] >= 5,
        "even_vs_odd": data["task_number"] % 2,
    }
    for split_name, assignment in splits.items():
        data["split"] = assignment
        for naming, condition in data.groupby("naming"):
            wide = condition.pivot_table(
                index="trial_id",
                columns="split",
                values="reward",
                aggfunc="mean",
            ).dropna()
            rho, p_value = safe_spearman(wide.iloc[:, 0], wide.iloc[:, 1])
            rows.append(
                {
                    "naming": naming,
                    "split": split_name,
                    "n_graphs": len(wide),
                    "spearman_rho": rho,
                    "spearman_p": p_value,
                }
            )
    return pd.DataFrame(rows)


def fit_full_aggregate(
    simulations: pd.DataFrame,
    outcomes: pd.DataFrame,
    final_grid: np.ndarray,
) -> pd.DataFrame:
    graph_observed = (
        outcomes.groupby(["trial_id", "naming"], as_index=False)
        .agg(
            reward=("reward", "mean"),
            success=("success", "mean"),
            unusable=("unusable", "mean"),
        )
    )
    trials = set(graph_observed["trial_id"])
    rows: list[dict] = []
    for mechanism in MECHANISMS:
        mechanism_simulations = simulations[
            simulations["mechanism"] == mechanism
        ]
        for naming in NAMINGS:
            observed = graph_observed[graph_observed["naming"] == naming]
            parameters = fit_corruption_parameters(
                mechanism_simulations, observed, trials, final_grid
            )
            predicted = predict_with_parameters(
                mechanism_simulations, parameters, trials
            )
            rows.append(
                {
                    "mechanism": mechanism,
                    "naming": naming,
                    "observed_reward": observed["reward"].mean(),
                    "predicted_reward": predicted["predicted_reward"].mean(),
                    "observed_success": observed["success"].mean(),
                    "predicted_success": predicted["predicted_success"].mean(),
                    "observed_unusable": observed["unusable"].mean(),
                    "predicted_unusable": predicted[
                        "predicted_unusable"
                    ].mean(),
                    **parameters,
                }
            )
    return pd.DataFrame(rows)


def make_figure(
    graph_continuity: pd.DataFrame,
    aggregate_fit: pd.DataFrame,
    cv_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.25))

    axis = axes[0]
    numeric = graph_continuity["lcs_retention_random_naming"]
    names = graph_continuity["lcs_retention_names_naming"]
    for left, right in zip(numeric, names):
        axis.plot([0, 1], [left, right], color="#b6b6b6", alpha=0.35, linewidth=0.6)
    axis.scatter(
        [0, 1],
        [numeric.mean(), names.mean()],
        s=55,
        color=["#2b6cb0", "#c53030"],
        zorder=3,
    )
    axis.set_xticks([0, 1], ["Numeric", "Names"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Early-candidate LCS retained")
    axis.set_title("a  CoT continuity")

    axis = axes[1]
    positions = np.arange(len(MECHANISMS))
    width = 0.34
    for offset, naming in [(-width / 2, "random_naming"), (width / 2, "names_naming")]:
        subset = aggregate_fit[aggregate_fit["naming"] == naming].set_index("mechanism")
        axis.bar(
            positions + offset,
            subset.loc[list(MECHANISMS), "predicted_reward"],
            width,
            label=DISPLAY_NAMES[naming],
            color="#2b6cb0" if naming == "random_naming" else "#c53030",
            alpha=0.8,
        )
        observed = subset["observed_reward"].iloc[0]
        axis.plot(
            [positions[0] + offset - width / 2, positions[-1] + offset + width / 2],
            [observed, observed],
            color="#222222",
            linestyle=":",
            linewidth=1,
        )
    axis.set_xticks(positions, ["Truncate", "Label", "Divert"], rotation=20)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Reward proportion")
    axis.set_title("b  Aggregate fit")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[2]
    for naming, marker, color in [
        ("random_naming", "o", "#2b6cb0"),
        ("names_naming", "s", "#c53030"),
    ]:
        subset = cv_metrics[cv_metrics["naming"] == naming].set_index("mechanism")
        axis.scatter(
            positions,
            subset.loc[list(MECHANISMS), "reward_spearman_rho"],
            marker=marker,
            s=45,
            color=color,
            label=DISPLAY_NAMES[naming],
        )
    axis.axhline(0, color="#777777", linewidth=0.8)
    axis.set_xticks(positions, ["Truncate", "Label", "Divert"], rotation=20)
    axis.set_ylim(-0.4, 0.55)
    axis.set_ylabel("Held-out reward rank correlation")
    axis.set_title("c  Graph-level prediction")
    axis.legend(frameon=False, fontsize=8)

    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def format_percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def write_report(
    output_path: Path,
    outcomes: pd.DataFrame,
    continuity: pd.DataFrame,
    continuity_summary: pd.DataFrame,
    aggregate_fit: pd.DataFrame,
    cv_metrics: pd.DataFrame,
    profile_reliability: pd.DataFrame,
    repetitions: int,
) -> None:
    primary = continuity_summary.set_index("metric").loc["lcs_retention"]
    valid = continuity_summary.set_index("metric").loc[
        "lcs_retention_valid_candidates_only"
    ]
    outcome_summary = outcomes.groupby("naming")[
        ["reward", "success", "unusable"]
    ].mean()

    aggregate_error = pd.DataFrame(
        {
            "reward": np.abs(
                aggregate_fit["predicted_reward"]
                - aggregate_fit["observed_reward"]
            ),
            "success": np.abs(
                aggregate_fit["predicted_success"]
                - aggregate_fit["observed_success"]
            ),
        }
    )
    max_reward_error = aggregate_error["reward"].max()
    max_success_error = aggregate_error["success"].max()

    lines = [
        "# Mechanism analysis: reproducible results",
        "",
        f"Generated with seed `{SEED}` using {repetitions:,} Monte Carlo repetitions "
        "per graph, corruption probability, and forced-final state.",
        "",
        "## Stored LLM outcomes",
        "",
        "| Encoding | Runs | Reward | Success | Unusable |",
        "|---|---:|---:|---:|---:|",
    ]
    for naming in NAMINGS:
        subset = outcomes[outcomes["naming"] == naming]
        values = outcome_summary.loc[naming]
        lines.append(
            f"| {DISPLAY_NAMES[naming]} | {len(subset):,} | "
            f"{format_percent(values['reward'])} | "
            f"{format_percent(values['success'])} | "
            f"{format_percent(values['unusable'])} |"
        )

    lines.extend(
        [
            "",
            "The intended design contains 900 attempts per encoding. The table "
            "summarizes the 888 numeric and 898 names rows that were actually "
            "stored. Thus numeric 0.0% means no explicit unusable row among "
            "recorded attempts; 12 numeric and two names attempts are unrecorded.",
            "",
            "## Early-reasoning continuity",
            "",
            f"The first arrow-delimited candidate path was extractable in "
            f"{len(continuity):,} substantive traces. The main exploratory comparison "
            f"uses {int(primary['n_run_pairs']):,} numeric/name run pairs spanning "
            f"{int(primary['n_graphs'])} graphs and averages prompt variants within "
            "graph before inference.",
            "",
            f"Normalized longest-common-subsequence retention fell from "
            f"{primary['numeric_mean']:.3f} under numeric labels to "
            f"{primary['names_mean']:.3f} under names "
            f"(difference {primary['names_minus_numeric']:+.3f}, graph-bootstrap "
            f"95% CI [{primary['bootstrap_ci_low']:+.3f}, "
            f"{primary['bootstrap_ci_high']:+.3f}], paired Wilcoxon "
            f"unadjusted p={primary['wilcoxon_p']:.4f}; Holm p across the three "
            f"continuity operationalizations="
            f"{primary['holm_p_continuity_family']:.4f}). Restricting both members of a pair "
            f"to graph-valid early candidates gives {valid['names_minus_numeric']:+.3f} "
            f"(p={valid['wilcoxon_p']:.4f}).",
            "",
            "This is exploratory evidence of weaker continuity, not a direct "
            "observation of an internal state. The LCS contrast does not survive "
            "correction across the three reasonable continuity operationalizations; "
            "the stricter edge-retention contrast is also directionally negative but "
            "not conventionally significant. The extraction rule sees explicit "
            "candidate paths only, and the completed-trace restriction is selective "
            "because unusable names runs have no stored substantive trace.",
            "",
            "## Fixed-search corruption controls",
            "",
            "A* produced a successful path for every graph. Search and its path were "
            "held fixed. After search, three alternative corruption processes were "
            "fit separately for each encoding: prefix truncation, node-label "
            "substitution, and diversion to another valid neighbor. Each has a general "
            "step-error probability and an additional probability of corruption at "
            "the transition to the final reward. The unusable-response probability is "
            "estimated directly from the training fold.",
            "",
            f"On the full data, truncation and label substitution reproduce reward and "
            f"success within 0.6 percentage points. Neighbor diversion reproduces the "
            f"direction and approximate size of the names penalty but fits less closely "
            f"(across all controls, largest absolute reward error "
            f"{format_percent(max_reward_error)}; largest success error "
            f"{format_percent(max_success_error)}). These are diagnostic counterexamples, "
            "not parsimonious cognitive models.",
            "",
            "Five-fold evaluation asks the stronger question: after parameters are fit "
            "on training graphs, do the controls identify which held-out graphs are "
            "difficult for GPT-4.1 CoT?",
            "",
            "| Corruption | Encoding | Held-out reward rho | Within-stratum rho | Hard-graph AUC | Reward MAE |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in cv_metrics.sort_values(["mechanism", "naming"]).iterrows():
        lines.append(
            f"| {row['mechanism']} | {DISPLAY_NAMES[row['naming']]} | "
            f"{row['reward_spearman_rho']:+.3f} | "
            f"{row['within_stratum_reward_rho']:+.3f} | "
            f"{row['hard_graph_auc']:.3f} | "
            f"{format_percent(row['reward_mae'])} |"
        )

    max_abs_rho = cv_metrics["reward_spearman_rho"].abs().max()
    min_abs_rho = cv_metrics["reward_spearman_rho"].abs().min()
    reliability_range = profile_reliability.groupby("naming")[
        "spearman_rho"
    ].mean()
    lines.extend(
        [
            "",
            f"Held-out behavior differs sharply across controls: absolute reward-rank "
            f"correlations range from {min_abs_rho:.3f} to {max_abs_rho:.3f}. "
            "Truncation and label substitution retain moderate graph-level predictive "
            "information, while neighbor diversion is near chance for numeric labels "
            "and weak for names. The proposed blanket claim that the symbolic controls "
            "do not predict held-out failures is therefore not supported. The supported "
            "claim is that matching aggregate outcomes alone does not identify the "
            "process; held-out graph structure provides additional discrimination.",
            "",
            f"For context, GPT-4.1 CoT's reward profile has split-half graph-level "
            f"reliability of approximately "
            f"{reliability_range['random_naming']:.3f} under numeric labels and "
            f"{reliability_range['names_naming']:.3f} under names (mean across "
            "first/last-five and odd/even prompt splits). The best symbolic controls "
            "therefore recover some, but not all, of the reproducible graph ranking.",
            "",
            "## Interpretation boundary",
            "",
            "Representation change clearly alters completion. It is also associated "
            "with weaker early-to-final continuity on one exploratory measure, although "
            "that result is not multiplicity-robust. Distinct fixed-search corruption "
            "accounts can mimic average effects but differ in held-out prediction. "
            "These controls do not establish that the LLM literally runs A*, nor that "
            "corruption occurs at any one modeled location.",
            "",
            "## Runtime environment",
            "",
            f"- Python: `{platform.python_version()}`",
            f"- Platform: `{platform.platform()}`",
            f"- NumPy: `{np.__version__}`",
            f"- pandas: `{pd.__version__}`",
            f"- SciPy: `{sys.modules['scipy'].__version__}`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/mechanism_experiments/results"),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=500,
        help="Monte Carlo repetitions per graph/probability/forced-final state.",
    )
    parser.add_argument(
        "--step-grid-size",
        type=int,
        default=31,
        help="Number of step-corruption probabilities from 0 to 0.15.",
    )
    parser.add_argument(
        "--final-grid-size",
        type=int,
        default=51,
        help="Number of final-reward corruption probabilities from 0 to 1.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse complete outputs and per-graph simulation checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = locate_repo_root()
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else root / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    outcomes_path = output_dir / "llm_run_outcomes.csv"
    continuity_path = output_dir / "continuity_run_level.csv"
    graph_continuity_path = output_dir / "continuity_graph_level.csv"
    continuity_summary_path = output_dir / "continuity_summary.csv"
    continuity_outputs = [
        outcomes_path,
        continuity_path,
        graph_continuity_path,
        continuity_summary_path,
    ]
    if args.resume and all(path.exists() for path in continuity_outputs):
        print("[1/5] Loading checkpointed GPT-4.1 CoT outcomes", flush=True)
        outcomes = pd.read_csv(outcomes_path)
        print("[2/5] Loading checkpointed continuity analysis", flush=True)
        continuity = pd.read_csv(continuity_path)
        graph_continuity = pd.read_csv(graph_continuity_path)
        continuity_summary = add_continuity_multiplicity(
            pd.read_csv(continuity_summary_path)
        )
        continuity_summary.to_csv(continuity_summary_path, index=False)
    else:
        print("[1/5] Loading stored GPT-4.1 CoT outcomes", flush=True)
        outcomes = load_run_outcomes(root)
        outcomes.to_csv(outcomes_path, index=False)

        print(
            "[2/5] Extracting early candidate paths and computing continuity",
            flush=True,
        )
        continuity = build_continuity_table(root, outcomes)
        graph_continuity, continuity_summary = continuity_statistics(continuity)
        continuity.to_csv(continuity_path, index=False)
        graph_continuity.to_csv(graph_continuity_path, index=False)
        continuity_summary.to_csv(continuity_summary_path, index=False)

    print(
        "[3/5] Simulating representation-dependent corruption after fixed A* search",
        flush=True,
    )
    graphs = load_fixed_search_graphs(root)
    step_grid = np.linspace(0.0, 0.15, args.step_grid_size)
    final_grid = np.linspace(0.0, 1.0, args.final_grid_size)
    simulations_path = output_dir / "symbolic_simulations.csv"
    expected_simulation_rows = len(graphs) * len(MECHANISMS) * len(step_grid) * 2
    if args.resume and simulations_path.exists():
        candidate_simulations = pd.read_csv(simulations_path)
        parameters_match = (
            len(candidate_simulations) == expected_simulation_rows
            and candidate_simulations["step_probability"].nunique()
            == len(step_grid)
        )
    else:
        parameters_match = False
    if parameters_match:
        simulations = candidate_simulations
        print("  using complete symbolic simulation checkpoint", flush=True)
    else:
        simulations = simulate_corruptions(
            graphs,
            probabilities=step_grid,
            repetitions=args.repetitions,
            checkpoint_dir=output_dir / "checkpoints",
        )
        simulations.to_csv(simulations_path, index=False)

    print(
        "[4/5] Fitting aggregate controls and evaluating held-out graphs",
        flush=True,
    )
    aggregate_fit = fit_full_aggregate(simulations, outcomes, final_grid)
    predictions, parameters, cv_metrics = cross_validate_corruption_models(
        simulations, outcomes, final_grid
    )
    profile_reliability = llm_profile_reliability(outcomes)
    aggregate_fit.to_csv(output_dir / "symbolic_aggregate_fit.csv", index=False)
    predictions.to_csv(
        output_dir / "symbolic_heldout_predictions.csv", index=False
    )
    parameters.to_csv(output_dir / "symbolic_cv_parameters.csv", index=False)
    cv_metrics.to_csv(output_dir / "symbolic_cv_metrics.csv", index=False)
    profile_reliability.to_csv(
        output_dir / "llm_profile_reliability.csv", index=False
    )

    print("[5/5] Writing figure and report", flush=True)
    make_figure(
        graph_continuity,
        aggregate_fit,
        cv_metrics,
        output_dir / "mechanism_summary.pdf",
    )
    write_report(
        output_dir / "report.md",
        outcomes,
        continuity,
        continuity_summary,
        aggregate_fit,
        cv_metrics,
        profile_reliability,
        args.repetitions,
    )
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
