"""Focused analysis of representation load and sequential CoT dynamics.

This script makes no model/API calls. It reconstructs the exact GPT-4.1 CoT
prompts from the repository and analyzes the already-stored reasoning traces.

Run from the repository root:

    DSPY_CACHEDIR=/tmp/thinkahead-dspy-cache \
      .venv/bin/python analysis/mechanism_experiments/trace_dynamics.py \
      --tokenizer-file resources/o200k_base.tiktoken

The tokenizer file is OpenAI's static ``o200k_base.tiktoken`` vocabulary. Its
expected SHA-256 is checked before use.
"""

from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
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
from scipy.stats import kendalltau, spearmanr, wilcoxon
import statsmodels.formula.api as smf
import tiktoken

from experiment.agent.planning_strategies import CoTStrategy
from experiment.experiment_configs import (
    GraphDescriptionOrder,
    GraphNaming,
    OutputFormat,
    TaskDescriptionID,
)
from experiment.task.task import Task

from analysis.mechanism_experiments.run import (
    NAMINGS,
    DISPLAY_NAMES,
    bootstrap_mean_ci,
    coordinate_edges,
    holm_adjust,
    label_to_coordinate,
    lcs_length,
    load_map_json,
    load_run_outcomes,
    parse_emitted_path,
    stable_seed,
)


TOKENIZER_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
SEED = 20_260_723

O200K_PATTERN = "|".join(
    [
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"""
        r"""[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"""
        r"""[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)

SEQUENTIAL_METRICS = [
    "candidate_count",
    "candidate_churn",
    "invalid_candidate_fraction",
    "candidate_repetition_fraction",
    "commitment_position",
    "first_final_similarity",
]
RESOURCE_METRICS = [
    "reasoning_tokens",
    "reasoning_characters",
    "emitted_path_tokens",
]
SERIALIZATION_ASSOCIATION_METRICS = [
    "prompt_tokens",
    "optimal_path_row_jump",
    "successor_first_fraction",
    "successor_neighbor_rank",
]
TRACE_ASSOCIATION_METRICS = [
    "reasoning_tokens",
    "candidate_count",
    "candidate_churn",
    "invalid_candidate_fraction",
    "candidate_repetition_fraction",
    "commitment_position",
]


def build_tokenizer(path: Path) -> tiktoken.Encoding:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TOKENIZER_SHA256:
        raise ValueError(
            f"Unexpected tokenizer SHA-256 for {path}: {digest}; "
            f"expected {TOKENIZER_SHA256}"
        )
    ranks: dict[bytes, int] = {}
    with path.open("rb") as handle:
        for line in handle:
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return tiktoken.Encoding(
        name="o200k_base_local",
        pat_str=O200K_PATTERN,
        mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": 199999, "<|endofprompt|>": 200018},
    )


def token_count(encoding: tiktoken.Encoding, value: object) -> float:
    if not isinstance(value, str):
        return math.nan
    return float(len(encoding.encode(value)))


def sorted_adjacency(map_json: dict) -> tuple[list[object], dict[object, list[object]]]:
    node_ids = [node["ID"] for node in map_json["nodes"]]
    adjacency = {node: [] for node in node_ids}
    for edge in map_json["links"]:
        source, target = edge["SOURCE"], edge["TARGET"]
        adjacency[source].append(target)
        adjacency[target].append(source)
    return sorted(node_ids), {
        node: sorted(neighbors) for node, neighbors in adjacency.items()
    }


def serialization_features(map_json: dict) -> dict[str, float]:
    node_order, adjacency = sorted_adjacency(map_json)
    rank = {node: index for index, node in enumerate(node_order)}
    denominator = max(1, len(node_order) - 1)
    path = list(map_json["optimal_path"])
    path_ranks = [rank[node] for node in path]
    tau = kendalltau(range(len(path_ranks)), path_ranks).statistic

    successor_ranks: list[float] = []
    successor_first: list[float] = []
    for node, successor in zip(path, path[1:]):
        neighbors = adjacency[node]
        index = neighbors.index(successor)
        successor_first.append(float(index == 0))
        successor_ranks.append(index / max(1, len(neighbors) - 1))

    rewards = list(map_json["reward_node_ids"])
    return {
        "n_nodes": float(len(node_order)),
        "optimal_path_length": float(len(path)),
        "optimal_path_row_tau": float(tau),
        "optimal_path_row_jump": float(
            np.mean(np.abs(np.diff(path_ranks))) / denominator
        ),
        "successor_first_fraction": float(np.mean(successor_first)),
        "successor_neighbor_rank": float(np.mean(successor_ranks)),
        "start_row_rank": float(rank[map_json["start"]] / denominator),
        "reward_row_rank": float(
            np.mean([rank[node] / denominator for node in rewards])
        ),
    }


def reconstruct_prompt_rows(
    outcomes: pd.DataFrame, encoding: tiktoken.Encoding
) -> pd.DataFrame:
    rows: list[dict] = []
    strategy = CoTStrategy()
    for _, run in outcomes.iterrows():
        task = Task(
            str(run["trial_id"]),
            TaskDescriptionID(str(run["task_id"])),
            GraphNaming(str(run["naming"])),
            GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES,
        )
        messages = strategy.build_messages(task, OutputFormat.IDS)
        system = messages[0]["content"]
        user = messages[1]["content"]
        map_json = load_map_json(ROOT, str(run["trial_id"]), str(run["naming"]))
        rows.append(
            {
                "trial_id": run["trial_id"],
                "task_id": int(run["task_id"]),
                "naming": run["naming"],
                "grid_size": run["grid_size"],
                "depth_id": int(run["depth_id"]),
                "prompt_tokens": token_count(encoding, system)
                + token_count(encoding, user),
                "user_prompt_tokens": token_count(encoding, user),
                "graph_tokens": token_count(encoding, task.graph_description),
                "prompt_characters": float(len(system) + len(user)),
                "graph_characters": float(len(task.graph_description)),
                **serialization_features(map_json),
            }
        )
    return pd.DataFrame(rows)


def candidate_regex(labels: Iterable[str]) -> tuple[re.Pattern, re.Pattern]:
    alternatives = "|".join(
        re.escape(label) for label in sorted(labels, key=len, reverse=True)
    )
    atom = rf"(?<![A-Za-z0-9_])(?:{alternatives})(?![A-Za-z0-9_])"
    sequence = re.compile(
        rf"(?P<sequence>{atom}(?:\s*(?:→|->|—>|⟶)\s*{atom})+)"
    )
    return sequence, re.compile(atom)


def all_candidate_paths(
    reasoning: str, labels: dict[str, tuple[int, int]]
) -> list[tuple[list[tuple[int, int]], float, str]]:
    sequence_pattern, atom_pattern = candidate_regex(labels)
    candidates: list[tuple[list[tuple[int, int]], float, str]] = []
    for match in sequence_pattern.finditer(reasoning):
        raw = match.group("sequence")
        tokens = atom_pattern.findall(raw)
        if len(tokens) >= 3 and len(set(tokens)) >= 3:
            candidates.append(
                (
                    [labels[token] for token in tokens],
                    match.start() / max(1, len(reasoning)),
                    raw,
                )
            )
    return candidates


def path_similarity(left: list[object], right: list[object]) -> float:
    if not left or not right:
        return math.nan
    return lcs_length(left, right) / max(len(left), len(right))


def repeated_line_fraction(reasoning: str) -> float:
    lines = []
    for line in reasoning.splitlines():
        normalized = re.sub(r"\s+", " ", line.strip().lower())
        if len(re.findall(r"\b\w+\b", normalized)) >= 4:
            lines.append(normalized)
    if not lines:
        return 0.0
    return 1.0 - len(set(lines)) / len(lines)


def repeated_ngram_fraction(reasoning: str, n: int = 8) -> float:
    words = re.findall(r"[A-Za-z0-9]+", reasoning.lower())
    if len(words) < n:
        return 0.0
    grams = list(zip(*(words[offset:] for offset in range(n))))
    return 1.0 - len(set(grams)) / len(grams)


def extract_trace_rows(
    outcomes: pd.DataFrame, encoding: tiktoken.Encoding
) -> pd.DataFrame:
    map_cache: dict[tuple[str, str], tuple[dict, dict, set]] = {}
    rows: list[dict] = []
    for _, run in outcomes.iterrows():
        key = (str(run["trial_id"]), str(run["naming"]))
        if key not in map_cache:
            map_json = load_map_json(ROOT, *key)
            labels = label_to_coordinate(map_json)
            map_cache[key] = (
                map_json,
                labels,
                coordinate_edges(map_json, labels),
            )
        _, labels, edges = map_cache[key]
        reasoning = run["reasoning"] if isinstance(run["reasoning"], str) else ""
        emitted = parse_emitted_path(run["path"], labels)
        candidates = all_candidate_paths(reasoning, labels) if reasoning else []
        coordinate_candidates = [candidate[0] for candidate in candidates]

        similarities = [
            path_similarity(candidate, emitted) for candidate in coordinate_candidates
        ]
        candidate_validity = [
            float(
                len(candidate) == len(set(candidate))
                and all(edge in edges for edge in zip(candidate, candidate[1:]))
            )
            for candidate in coordinate_candidates
        ]
        churn = [
            1.0 - path_similarity(left, right)
            for left, right in zip(coordinate_candidates, coordinate_candidates[1:])
        ]
        changed_churn = [
            value
            for value, left, right in zip(
                churn, coordinate_candidates, coordinate_candidates[1:]
            )
            if left != right
        ]
        adjacent_repeats = [
            float(left == right)
            for left, right in zip(
                coordinate_candidates, coordinate_candidates[1:]
            )
        ]
        committed_indices = [
            index for index, similarity in enumerate(similarities) if similarity >= 0.8
        ]
        commitment_position = (
            candidates[committed_indices[0]][1] if committed_indices else 1.0
        )
        candidate_tuples = [tuple(candidate) for candidate in coordinate_candidates]

        label_pattern = re.compile(
            "|".join(
                rf"(?<![A-Za-z0-9_]){re.escape(label)}(?![A-Za-z0-9_])"
                for label in sorted(labels, key=len, reverse=True)
            )
        )
        mentioned = label_pattern.findall(reasoning) if reasoning else []
        rows.append(
            {
                "trial_id": run["trial_id"],
                "task_id": int(run["task_id"]),
                "naming": run["naming"],
                "grid_size": run["grid_size"],
                "depth_id": int(run["depth_id"]),
                "reward": float(run["reward"]),
                "success": float(run["success"]),
                "unusable": float(run["unusable"]),
                "has_reasoning": float(bool(reasoning)),
                "has_emitted_path": float(bool(emitted)),
                "reasoning_tokens": (
                    token_count(encoding, reasoning) if reasoning else math.nan
                ),
                "reasoning_characters": float(len(reasoning)) if reasoning else math.nan,
                "emitted_path_tokens": token_count(encoding, run["path"]),
                "candidate_count": (
                    float(len(candidates)) if reasoning else math.nan
                ),
                "unique_candidate_count": (
                    float(len(set(candidate_tuples))) if reasoning else math.nan
                ),
                "candidate_repetition_fraction": (
                    1.0 - len(set(candidate_tuples)) / len(candidate_tuples)
                    if candidate_tuples
                    else math.nan
                ),
                "candidate_churn": float(np.mean(churn)) if churn else math.nan,
                "changed_candidate_churn": (
                    float(np.mean(changed_churn)) if changed_churn else math.nan
                ),
                "adjacent_candidate_repeat_fraction": (
                    float(np.mean(adjacent_repeats))
                    if adjacent_repeats
                    else math.nan
                ),
                "dominant_candidate_fraction": (
                    max(Counter(candidate_tuples).values())
                    / len(candidate_tuples)
                    if candidate_tuples
                    else math.nan
                ),
                "invalid_candidate_fraction": (
                    1.0 - float(np.mean(candidate_validity))
                    if candidate_validity
                    else math.nan
                ),
                "first_final_similarity": (
                    float(similarities[0]) if similarities else math.nan
                ),
                "last_final_similarity": (
                    float(similarities[-1]) if similarities else math.nan
                ),
                "best_final_similarity": (
                    float(max(similarities)) if similarities else math.nan
                ),
                "similarity_improvement": (
                    float(similarities[-1] - similarities[0])
                    if similarities
                    else math.nan
                ),
                "commitment_position": (
                    float(commitment_position) if candidates else math.nan
                ),
                "ever_committed": float(bool(committed_indices))
                if candidates
                else math.nan,
                "repeated_line_fraction": (
                    repeated_line_fraction(reasoning) if reasoning else math.nan
                ),
                "repeated_8gram_fraction": (
                    repeated_ngram_fraction(reasoning) if reasoning else math.nan
                ),
                "label_mentions_per_100_tokens": (
                    100.0 * len(mentioned) / token_count(encoding, reasoning)
                    if reasoning
                    else math.nan
                ),
                "unique_label_coverage": (
                    len(set(mentioned)) / len(labels) if reasoning else math.nan
                ),
                "impossibility_language": float(
                    bool(
                        re.search(
                            r"\b(impossible|not possible|no valid path|"
                            r"best possible|cannot (?:visit|reach|include))\b",
                            reasoning,
                            flags=re.IGNORECASE,
                        )
                    )
                )
                if reasoning
                else math.nan,
                "backtracking_language": float(
                    bool(
                        re.search(
                            r"\b(backtrack|alternative|alternate|dead end|"
                            r"stuck|try another|different approach)\b",
                            reasoning,
                            flags=re.IGNORECASE,
                        )
                    )
                )
                if reasoning
                else math.nan,
                "candidate_excerpt": " || ".join(
                    candidate[2] for candidate in candidates[:5]
                ),
            }
        )
    return pd.DataFrame(rows)


def paired_graph_summary(
    frame: pd.DataFrame,
    metrics: list[str],
    *,
    family: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    graph_parts: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for metric in metrics:
        paired = frame.pivot_table(
            index=["trial_id", "task_id"],
            columns="naming",
            values=metric,
            aggfunc="first",
        ).dropna(subset=list(NAMINGS))
        graph = paired.groupby(level="trial_id").mean()
        difference = graph["names_naming"] - graph["random_naming"]
        if len(difference) == 0:
            continue
        low, high = bootstrap_mean_ci(
            difference, seed=stable_seed(SEED, family, metric)
        )
        nonzero = difference[np.abs(difference) > 1e-12]
        p_value = (
            float(wilcoxon(nonzero, zero_method="wilcox").pvalue)
            if len(nonzero)
            else 1.0
        )
        summary_rows.append(
            {
                "family": family,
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
        part = graph.rename(
            columns={
                "random_naming": f"{metric}_random_naming",
                "names_naming": f"{metric}_names_naming",
            }
        )
        part[f"{metric}_difference"] = difference
        graph_parts.append(part)

    summary = pd.DataFrame(summary_rows)
    summary["holm_p_within_family"] = holm_adjust(summary["wilcoxon_p"])
    graph_level = pd.concat(graph_parts, axis=1).reset_index()
    return graph_level, summary


def graph_level_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    means = outcomes.pivot_table(
        index="trial_id",
        columns="naming",
        values=["reward", "success", "unusable"],
        aggfunc="mean",
    )
    result = pd.DataFrame(index=means.index)
    for metric in ("reward", "success", "unusable"):
        for naming in NAMINGS:
            result[f"{metric}_{naming}"] = means[(metric, naming)]
        result[f"{metric}_difference"] = (
            means[(metric, "names_naming")]
            - means[(metric, "random_naming")]
        )
    return result.reset_index()


def association_table(
    graph_features: pd.DataFrame,
    outcomes: pd.DataFrame,
    metrics: list[str],
    family: str,
) -> pd.DataFrame:
    merged = graph_features.merge(outcomes, on="trial_id", validate="one_to_one")
    rows: list[dict] = []
    for metric in metrics:
        subset = merged[[f"{metric}_difference", "reward_difference"]].dropna()
        test = spearmanr(
            subset[f"{metric}_difference"], subset["reward_difference"]
        )
        rows.append(
            {
                "family": family,
                "metric": metric,
                "n_graphs": len(subset),
                "spearman_rho_with_reward_difference": float(test.statistic),
                "spearman_p": float(test.pvalue),
            }
        )
    result = pd.DataFrame(rows)
    result["holm_p_within_family"] = holm_adjust(result["spearman_p"])
    return result


def unusable_length_model(
    prompts: pd.DataFrame, outcomes: pd.DataFrame
) -> tuple[pd.DataFrame, str]:
    data = outcomes.merge(
        prompts[
            [
                "trial_id",
                "task_id",
                "naming",
                "prompt_tokens",
                "graph_tokens",
            ]
        ],
        on=["trial_id", "task_id", "naming"],
        validate="one_to_one",
    )
    data = data[data["naming"] == "names_naming"].copy()
    data["stratum"] = data["grid_size"].astype(str) + "_" + data["task_id"].astype(str)
    data["prompt_tokens_centered"] = data["prompt_tokens"] - data.groupby(
        "stratum"
    )["prompt_tokens"].transform("mean")
    scale = data["prompt_tokens_centered"].std()
    data["prompt_tokens_centered_z"] = data["prompt_tokens_centered"] / scale
    # A linear probability model avoids the complete/quasi-separation caused by
    # task/grid strata with no unusable outputs. The predictor is centered
    # within every grid-size × task-wording stratum; graph-clustered covariance
    # accounts for the repeated prompt wordings for each graph.
    model = smf.ols(
        "unusable ~ prompt_tokens_centered_z + C(stratum)", data=data
    ).fit(cov_type="cluster", cov_kwds={"groups": data["trial_id"]})
    coefficient = model.params["prompt_tokens_centered_z"]
    low, high = model.conf_int().loc["prompt_tokens_centered_z"]
    row = pd.DataFrame(
        [
            {
                "condition": "names_naming",
                "n_runs": len(data),
                "n_unusable": int(data["unusable"].sum()),
                "within_stratum_prompt_token_sd": scale,
                "risk_difference_per_1sd": coefficient,
                "ci_low": low,
                "ci_high": high,
                "cluster_robust_p": model.pvalues["prompt_tokens_centered_z"],
            }
        ]
    )
    return row, model.summary().as_text()


def qualitative_index(
    traces: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    substantive = traces[
        (traces["has_reasoning"] == 1) & (traces["has_emitted_path"] == 1)
    ].copy()
    outcome_pair = outcomes.pivot_table(
        index=["trial_id", "task_id"],
        columns="naming",
        values="reward",
        aggfunc="first",
    ).dropna(subset=list(NAMINGS))
    outcome_pair["reward_difference"] = (
        outcome_pair["names_naming"] - outcome_pair["random_naming"]
    )
    trace_pair = substantive.pivot_table(
        index=["trial_id", "task_id"],
        columns="naming",
        values="has_reasoning",
        aggfunc="first",
    ).dropna(subset=list(NAMINGS))
    inspectable = outcome_pair.join(
        trace_pair, how="inner", rsuffix="_has_reasoning"
    )
    largest_loss = inspectable.nsmallest(
        5, "reward_difference"
    ).reset_index()
    selections: list[dict] = []
    for _, pair in largest_loss.iterrows():
        selections.append(
            {
                "selection": "largest_substantive_reward_loss",
                "trial_id": pair["trial_id"],
                "task_id": int(pair["task_id"]),
                "score": float(pair["reward_difference"]),
            }
        )

    names = substantive[
        (substantive["naming"] == "names_naming")
        & substantive["candidate_repetition_fraction"].notna()
        & (substantive["candidate_count"] >= 5)
    ].merge(
        outcome_pair[["reward_difference"]].reset_index(),
        on=["trial_id", "task_id"],
        how="inner",
        validate="one_to_one",
    )
    high_repetition = names[names["reward_difference"] <= -0.25].nlargest(
        5, "candidate_repetition_fraction"
    )
    for _, row in high_repetition.iterrows():
        selections.append(
            {
                "selection": "high_names_repetition_with_loss",
                "trial_id": row["trial_id"],
                "task_id": int(row["task_id"]),
                "score": float(row["candidate_repetition_fraction"]),
            }
        )

    used_controls: set[tuple[str, int]] = set()
    for _, target in high_repetition.iterrows():
        candidates = names[
            (names["grid_size"] == target["grid_size"])
            & (names["task_id"] == target["task_id"])
            & (names["reward"] == 1)
            & (names["candidate_repetition_fraction"] <= 0.1)
        ].sort_values(
            ["candidate_repetition_fraction", "candidate_count", "trial_id"]
        )
        for _, control in candidates.iterrows():
            key = (str(control["trial_id"]), int(control["task_id"]))
            if key not in used_controls:
                used_controls.add(key)
                selections.append(
                    {
                        "selection": "matched_low_repetition_names_success",
                        "trial_id": key[0],
                        "task_id": key[1],
                        "score": float(
                            control["candidate_repetition_fraction"]
                        ),
                    }
                )
                break

    chosen = pd.DataFrame(selections).drop_duplicates(
        ["selection", "trial_id", "task_id"]
    )
    expanded = chosen.merge(
        traces,
        on=["trial_id", "task_id"],
        how="left",
        validate="one_to_many",
    )
    return expanded[
        [
            "selection",
            "trial_id",
            "task_id",
            "score",
            "naming",
            "reward",
            "success",
            "unusable",
            "reasoning_tokens",
            "candidate_count",
            "candidate_churn",
            "changed_candidate_churn",
            "adjacent_candidate_repeat_fraction",
            "dominant_candidate_fraction",
            "invalid_candidate_fraction",
            "candidate_repetition_fraction",
            "commitment_position",
            "first_final_similarity",
            "candidate_excerpt",
        ]
    ].sort_values(["selection", "score", "trial_id", "task_id", "naming"])


def make_figure(
    prompt_summary: pd.DataFrame,
    sequential_summary: pd.DataFrame,
    associations: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    selected_prompt = prompt_summary[
        prompt_summary["metric"].isin(["prompt_tokens", "graph_tokens"])
    ]
    x = np.arange(len(selected_prompt))
    width = 0.34
    axes[0].bar(
        x - width / 2,
        selected_prompt["numeric_mean"],
        width,
        label="Numeric",
        color="#4C78A8",
    )
    axes[0].bar(
        x + width / 2,
        selected_prompt["names_mean"],
        width,
        label="Names",
        color="#F58518",
    )
    axes[0].set_xticks(x, ["Full prompt", "Graph only"])
    axes[0].set_ylabel("o200k tokens")
    axes[0].set_title("Representation load")
    axes[0].legend(frameon=False)

    display_metrics = [
        "candidate_churn",
        "invalid_candidate_fraction",
        "candidate_repetition_fraction",
        "commitment_position",
    ]
    plot_seq = sequential_summary.set_index("metric").loc[display_metrics]
    y = np.arange(len(plot_seq))
    differences = plot_seq["names_minus_numeric"]
    low = differences - plot_seq["bootstrap_ci_low"]
    high = plot_seq["bootstrap_ci_high"] - differences
    axes[1].errorbar(
        differences,
        y,
        xerr=np.vstack([low, high]),
        fmt="o",
        color="#6F4E7C",
        capsize=3,
    )
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_yticks(
        y, ["Candidate churn", "Invalid candidates", "Repeated candidates", "Commitment position"]
    )
    axes[1].set_xlabel("Names − numeric")
    axes[1].set_title("Sequential trace dynamics")

    plot_assoc = associations[
        associations["family"] == "pre_input_serialization"
    ].copy()
    y = np.arange(len(plot_assoc))
    axes[2].barh(
        y,
        plot_assoc["spearman_rho_with_reward_difference"],
        color="#54A24B",
    )
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_yticks(
        y,
        [
            "Prompt tokens",
            "Path row jumps",
            "Successor first",
            "Successor rank",
        ],
    )
    axes[2].set_xlabel(r"Spearman $\rho$ with reward change")
    axes[2].set_title("Graph-level associations")
    fig.tight_layout()
    fig.savefig(RESULTS / "trace_dynamics_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt_p(value: float) -> str:
    return "<.001" if value < 0.001 else f"{value:.3f}"


def write_report(
    outcomes: pd.DataFrame,
    prompts: pd.DataFrame,
    traces: pd.DataFrame,
    comparison: pd.DataFrame,
    associations: pd.DataFrame,
    unusable_model: pd.DataFrame,
) -> None:
    lookup = comparison.set_index("metric")
    assoc = associations.set_index(["family", "metric"])
    candidate_coverage = (
        traces[(traces["has_reasoning"] == 1) & (traces["has_emitted_path"] == 1)]
        .groupby("naming")["candidate_count"]
        .agg(["count", lambda x: np.mean(x > 0)])
    )
    candidate_coverage.columns = ["substantive_runs", "arrow_candidate_fraction"]
    failures = outcomes.groupby("naming")["unusable"].agg(["count", "sum", "mean"])

    def line(metric: str) -> str:
        row = lookup.loc[metric]
        return (
            f"{metric}: numeric {row['numeric_mean']:.3f}, names "
            f"{row['names_mean']:.3f}, difference "
            f"{row['names_minus_numeric']:+.3f}, 95% graph-bootstrap CI "
            f"[{row['bootstrap_ci_low']:+.3f}, {row['bootstrap_ci_high']:+.3f}], "
            f"Holm p={fmt_p(row['holm_p_within_family'])}"
        )

    def assoc_line(family: str, metric: str) -> str:
        row = assoc.loc[(family, metric)]
        return (
            f"{metric}: rho={row['spearman_rho_with_reward_difference']:+.3f}, "
            f"Holm p={fmt_p(row['holm_p_within_family'])}, "
            f"n={int(row['n_graphs'])} graphs"
        )

    model = unusable_model.iloc[0]
    report = f"""# Stored-CoT representation and sequential-dynamics analysis

## Scope and validity

This analysis makes no new language-model calls. It uses all {len(outcomes):,}
stored GPT-4.1 CoT runs ({int(failures.loc['random_naming', 'count']):,}
numeric and {int(failures.loc['names_naming', 'count']):,} names), reconstructs
their exact prompts with the repository's DSPy adapter, and tokenizes them with
the GPT-4.1-compatible `o200k_base` vocabulary whose SHA-256 was verified.
Reported prompt-token counts sum system and user message content; the constant
two-message framing overhead is omitted and cannot affect condition contrasts.
Inference is paired at graph/task and then aggregated to the graph level.
Families of related tests use Holm correction.

The intended design contains 900 attempts per encoding. Twelve numeric and two
names attempts are absent from the stored files. The
{int(failures.loc['names_naming', 'sum'])} recorded unusable names outputs
contain no stored reasoning text, so their internal dynamics cannot be
recovered. No recorded numeric row is explicitly marked unusable, but the
unrecorded attempts prevent interpreting that as a literal zero across all
intended attempts. Recorded failures remain included in outcome and failure
analyses, while trace comparisons necessarily condition on a substantive
response.

## 1. The manipulation changes serialization, but not by simply adding tokens

- {line('prompt_tokens')}
- {line('graph_tokens')}
- {line('prompt_characters')}

The formatter sorts labels *after* relabeling. Numeric and names prompts thus
differ not only in identifier form but also in node-row order and neighbor
order. Names make the prompt longer in characters but *shorter* under the
model tokenizer because common names compress efficiently. The pre-input
feature/reward-loss associations were:

- {assoc_line('pre_input_serialization', 'prompt_tokens')}
- {assoc_line('pre_input_serialization', 'optimal_path_row_jump')}
- {assoc_line('pre_input_serialization', 'successor_first_fraction')}
- {assoc_line('pre_input_serialization', 'successor_neighbor_rank')}

For names runs, a one-SD increase in prompt length *within grid-size × task
wording strata* was associated with an unusable-response risk difference of
{model['risk_difference_per_1sd']:+.3f} (cluster-robust 95% CI
[{model['ci_low']:+.3f}, {model['ci_high']:+.3f}],
p={fmt_p(model['cluster_robust_p'])}).
This is observational and does not isolate length from graph structure.

## 2. Sequential behavior in substantive CoT traces

Arrow-delimited candidate paths were found in
{candidate_coverage.loc['random_naming', 'arrow_candidate_fraction']:.1%} of
{int(candidate_coverage.loc['random_naming', 'substantive_runs'])} substantive
numeric traces and
{candidate_coverage.loc['names_naming', 'arrow_candidate_fraction']:.1%} of
{int(candidate_coverage.loc['names_naming', 'substantive_runs'])} substantive
names traces.

- {line('reasoning_tokens')}
- {line('candidate_count')}
- {line('candidate_churn')}
- {line('invalid_candidate_fraction')}
- {line('candidate_repetition_fraction')}
- {line('adjacent_candidate_repeat_fraction')}
- {line('changed_candidate_churn')}
- {line('dominant_candidate_fraction')}
- {line('commitment_position')}
- {line('first_final_similarity')}

Graph-level associations between names-minus-numeric trace changes and the
names-minus-numeric reward change were:

- {assoc_line('post_output_trace', 'reasoning_tokens')}
- {assoc_line('post_output_trace', 'candidate_count')}
- {assoc_line('post_output_trace', 'candidate_churn')}
- {assoc_line('post_output_trace', 'invalid_candidate_fraction')}
- {assoc_line('post_output_trace', 'candidate_repetition_fraction')}
- {assoc_line('post_output_trace', 'commitment_position')}

These trace/outcome correlations are post-treatment descriptions, not causal
mediation estimates: both the trace and final answer are generated by the same
model response.

## Interpretation

The cleanest conclusion supported by the current data is not a unique
"noise" mechanism, nor simple context-length pressure. Name labels use fewer
input tokens and within-condition prompt length does not predict unusable
responses. Among substantive traces, the representation effect looks more
like *sticky sequential search*: more candidate sequences are verbalized,
previous candidates recur more often, successive candidates overlap more,
and the trace commits to something close to its final answer earlier. It is
not accompanied by more invalid candidate walks on average. Across graphs,
larger increases in repetition and earlier commitment track larger reward
losses, but these are post-output associations rather than causal mediation.

The order-control analysis in `order_control_report.md` provides the stronger
pre-input result: solution-aligned external sequence order largely attenuates
the names penalty. Taken together, the evidence is consistent with arbitrary
binding and serialization making the self-generated context more
perseverative or prematurely committed. It does not distinguish binding
difficulty from changed attention over reordered rows. The unusable
length-truncated responses may be an extreme continuation of this process,
but cannot be inspected internally because the API logs saved no partial text.

See `trace_comparisons.csv`, `trace_graph_associations.csv`, and
`qualitative_trace_index.csv` for the complete auditable results.
"""
    (RESULTS / "trace_dynamics_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer-file",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "resources" / "o200k_base.tiktoken",
    )
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    encoding = build_tokenizer(args.tokenizer_file)

    print("Loading and reconstructing stored runs...", flush=True)
    outcomes = load_run_outcomes(ROOT)
    outcomes["task_id"] = outcomes["task_id"].astype(int)
    prompts = reconstruct_prompt_rows(outcomes, encoding)
    traces = extract_trace_rows(outcomes, encoding)
    prompts.to_csv(RESULTS / "prompt_features.csv", index=False)
    traces.to_csv(RESULTS / "trace_features.csv", index=False)

    print("Computing paired graph-level comparisons...", flush=True)
    prompt_metrics = [
        "prompt_tokens",
        "graph_tokens",
        "prompt_characters",
        "graph_characters",
        "optimal_path_row_tau",
        "optimal_path_row_jump",
        "successor_first_fraction",
        "successor_neighbor_rank",
        "start_row_rank",
        "reward_row_rank",
    ]
    prompt_graph, prompt_summary = paired_graph_summary(
        prompts, prompt_metrics, family="pre_input"
    )
    resource_graph, resource_summary = paired_graph_summary(
        traces, RESOURCE_METRICS, family="resource"
    )
    sequential_graph, sequential_summary = paired_graph_summary(
        traces, SEQUENTIAL_METRICS, family="sequential"
    )
    secondary_metrics = [
        "last_final_similarity",
        "best_final_similarity",
        "similarity_improvement",
        "ever_committed",
        "changed_candidate_churn",
        "adjacent_candidate_repeat_fraction",
        "dominant_candidate_fraction",
        "repeated_line_fraction",
        "repeated_8gram_fraction",
        "label_mentions_per_100_tokens",
        "unique_label_coverage",
        "impossibility_language",
        "backtracking_language",
    ]
    secondary_graph, secondary_summary = paired_graph_summary(
        traces, secondary_metrics, family="secondary"
    )
    comparison = pd.concat(
        [prompt_summary, resource_summary, sequential_summary, secondary_summary],
        ignore_index=True,
    )
    comparison.to_csv(RESULTS / "trace_comparisons.csv", index=False)

    graph_features = prompt_graph.merge(
        resource_graph, on="trial_id", how="outer", validate="one_to_one"
    ).merge(
        sequential_graph, on="trial_id", how="outer", validate="one_to_one"
    ).merge(
        secondary_graph, on="trial_id", how="outer", validate="one_to_one"
    )
    graph_features.to_csv(RESULTS / "trace_graph_level.csv", index=False)
    outcome_graph = graph_level_outcomes(outcomes)
    pre_associations = association_table(
        prompt_graph,
        outcome_graph,
        SERIALIZATION_ASSOCIATION_METRICS,
        "pre_input_serialization",
    )
    trace_associations = association_table(
        graph_features,
        outcome_graph,
        TRACE_ASSOCIATION_METRICS,
        "post_output_trace",
    )
    associations = pd.concat(
        [pre_associations, trace_associations], ignore_index=True
    )
    associations.to_csv(RESULTS / "trace_graph_associations.csv", index=False)

    print("Modeling unusable-response association and selecting audit traces...", flush=True)
    failure_model, failure_model_text = unusable_length_model(prompts, outcomes)
    failure_model.to_csv(RESULTS / "unusable_prompt_length_model.csv", index=False)
    (RESULTS / "unusable_prompt_length_model.txt").write_text(
        failure_model_text, encoding="utf-8"
    )
    selected = qualitative_index(traces, outcomes)
    selected.to_csv(RESULTS / "qualitative_trace_index.csv", index=False)

    make_figure(prompt_summary, sequential_summary, associations)
    write_report(
        outcomes,
        prompts,
        traces,
        comparison,
        associations,
        failure_model,
    )
    print(f"Wrote focused trace analysis to {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
