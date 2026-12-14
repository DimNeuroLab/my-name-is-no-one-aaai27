#!/usr/bin/env python3
"""Build human-reference and benchmark summary tables.

The script uses only bundled files. It is intentionally separate from headline
verification: these tables expand documentation without changing the frozen
main-paper estimators.
"""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

REWARD_RE = re.compile(r"R(\d+)_((?:\d+_)+)$")


def reward_nodes(trial_id: str) -> set[int]:
    match = REWARD_RE.search(trial_id)
    if not match:
        raise ValueError(f"Cannot parse rewards from {trial_id}")
    expected = int(match.group(1))
    nodes = {int(x) for x in match.group(2).strip("_").split("_")}
    if len(nodes) != expected:
        raise ValueError(f"Reward count mismatch for {trial_id}")
    return nodes


def path_nodes(value: object) -> list[int]:
    if pd.isna(value):
        return []
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
    else:
        parsed = value
    return [int(x) for x in parsed]


def percentile_interval(values: np.ndarray, rng: np.random.Generator, reps: int) -> tuple[float, float]:
    n = len(values)
    draws = rng.integers(0, n, size=(reps, n))
    means = values[draws].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))



def holm_adjust(pvalues: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in original order."""
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    m = len(pvalues)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def load_factorial_cell(root: Path, naming: str, order: str) -> pd.DataFrame:
    path = (
        root
        / "core_benchmark/results/gpt-4.1-2025-04-14/CoTStrategy"
        / naming
        / order
        / "ids/1/path_analysis_results.csv"
    )
    frame = pd.read_csv(path)[
        ["TrialID", "percentage_total_rewards_collected_in_valid_segment"]
    ].copy()
    frame["reward_percentage"] = pd.to_numeric(
        frame["percentage_total_rewards_collected_in_valid_segment"], errors="raise"
    )
    frame["reward"] = frame["reward_percentage"] / 100.0
    return frame[["TrialID", "reward_percentage", "reward"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.package_root.resolve()
    out = args.output_dir.resolve() if args.output_dir is not None else root / "results"
    out.mkdir(exist_ok=True)

    combined = pd.read_csv(root / "core_benchmark/data/combined_df.csv")
    trial_set = set(combined["TrialID"])
    subjects = pd.read_csv(root / "core_benchmark/data/subject_trial_data.csv")
    subjects = subjects[subjects["TrialID"].isin(trial_set)].copy()
    subjects["reward"] = [
        len(set(path_nodes(path)) & reward_nodes(trial)) / len(reward_nodes(trial))
        for path, trial in zip(subjects["path_until_backtrack"], subjects["TrialID"])
    ]

    participant = (
        subjects.groupby("subjID", as_index=False)
        .agg(n_graphs=("reward", "size"), reward_mean=("reward", "mean"), complete_success=("success_first_try", "mean"))
        .sort_values("subjID")
    )
    participant.to_csv(out / "human_reference_participants.csv", index=False)

    pivot = subjects.pivot(index="subjID", columns="TrialID", values="reward").sort_index(axis=1)
    loo_rows = []
    for subject_id, row in pivot.iterrows():
        others = pivot.drop(index=subject_id).mean(axis=0)
        rho = spearmanr(row.to_numpy(), others.to_numpy(), nan_policy="omit").statistic
        loo_rows.append({"subjID": subject_id, "spearman_rho_vs_other_participants": rho})
    loo = pd.DataFrame(loo_rows).sort_values("subjID")
    loo.to_csv(out / "human_loo_graph_correlations.csv", index=False)

    human_profile = combined.query("model == 'all subjs' and strategy == 'Human'").set_index("TrialID")[
        "percentage_total_rewards_collected_in_valid_segment"
    ]
    rng = np.random.default_rng(args.seed)
    benchmark_rows = []
    for (model, strategy), group in combined.groupby(["model", "strategy"], sort=False):
        values = group["percentage_total_rewards_collected_in_valid_segment"].to_numpy(float) / 100.0
        lo, hi = percentile_interval(values, rng, args.repetitions)
        shared = group.set_index("TrialID")["percentage_total_rewards_collected_in_valid_segment"].to_frame("agent").join(
            human_profile.rename("human"), how="inner"
        )
        rho = spearmanr(shared["agent"], shared["human"], nan_policy="omit").statistic
        benchmark_rows.append({
            "model": model,
            "strategy": strategy,
            "n_graphs": len(group),
            "reward_mean": values.mean(),
            "reward_ci95_low": lo,
            "reward_ci95_high": hi,
            "complete_success": group["task_completed_successfully"].mean(),
            "spearman_rho_vs_human_graph_profile": rho,
        })
    pd.DataFrame(benchmark_rows).to_csv(out / "benchmark_summary_extended.csv", index=False)

    mapping = (
        pd.read_csv(root / "core_benchmark/data/mistake_regr_df.csv")[["TrialID", "depth_id", "grid_size"]]
        .dropna()
        .drop_duplicates("TrialID")
    )
    merged = combined.merge(mapping, on="TrialID", how="left", validate="many_to_one")
    depth_grid = (
        merged.groupby(["model", "strategy", "depth_id", "grid_size"], as_index=False)
        .agg(
            n_graphs=("TrialID", "size"),
            reward_mean=("percentage_total_rewards_collected_in_valid_segment", lambda x: x.mean() / 100.0),
            complete_success=("task_completed_successfully", "mean"),
        )
    )
    depth_grid.to_csv(out / "benchmark_by_depth_grid.csv", index=False)

    # GPT-4.1 CoT paired Names-minus-Numeric contrasts in the four ordering cells.
    # The same seed/repetition count as the benchmark bootstrap is
    # used, with an independent RNG so this table remains stable if earlier tables
    # gain or lose bootstrap calls.
    order_specs = [
        ("sorted_nodes_sorted_edges", "identifier / identifier"),
        ("sorted_nodes_optimal_ordered_edges", "identifier / solution"),
        ("optimal_ordered_nodes_sorted_edges", "solution / identifier"),
        ("optimal_ordered_nodes_optimal_ordered_edges", "solution / solution"),
    ]
    factorial_rng = np.random.default_rng(args.seed)
    factorial_rows: list[dict[str, float | int | str]] = []
    raw_pvalues: list[float] = []
    for order, label in order_specs:
        numeric = load_factorial_cell(root, "random_naming", order)
        names = load_factorial_cell(root, "names_naming", order)
        paired = numeric.merge(names, on="TrialID", suffixes=("_numeric", "_names"), validate="one_to_one")
        differences = (
            paired["reward_percentage_names"] - paired["reward_percentage_numeric"]
        ).to_numpy(float) / 100.0
        lo, hi = percentile_interval(differences, factorial_rng, args.repetitions)
        pvalue = float(wilcoxon(differences, zero_method="wilcox", method="auto").pvalue)
        raw_pvalues.append(pvalue)
        factorial_rows.append({
            "order_condition": label,
            "n_pairs": len(differences),
            "paired_names_minus_numeric": differences.mean(),
            "ci95_low": lo,
            "ci95_high": hi,
            "wilcoxon_p": pvalue,
            "unpaired_cell_mean_difference": names["reward"].mean() - numeric["reward"].mean(),
        })
    adjusted = holm_adjust(raw_pvalues)
    for row, pvalue in zip(factorial_rows, adjusted):
        row["holm_p"] = pvalue
    pd.DataFrame(factorial_rows).to_csv(out / "factorial_paired_contrasts.csv", index=False)

    print(f"Wrote tables to {out}")


if __name__ == "__main__":
    main()
