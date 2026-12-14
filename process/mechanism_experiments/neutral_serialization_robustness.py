#!/usr/bin/env python3
"""Secondary diagnostics for identifier-dependent neutral serialization.

This script uses only stored GPT-4.1 CoT responses and the existing 90-graph
serialization audit. It does not make model calls and does not estimate a
label-only causal effect. It asks three narrower questions:

1. Do graphs with larger Numeric--Names order changes show larger reward gaps?
2. Is the negative Numeric--Names point estimate confined to one prompt wording?
3. Is it confined to one of the two graph-rendering formats?

All outcome contrasts are formed on matched graph/task pairs before aggregation,
so absent calls cannot create an unpaired representation mean. Outputs are
written to ``process/mechanism_experiments/results`` by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
RUNS_FILE = DEFAULT_RESULTS / "llm_run_outcomes.csv"
AUDIT_FILE = DEFAULT_RESULTS / "neutral_serialization_audit.csv"

N_BOOTSTRAP = 5000
SEED = 42
NAMING_NUMERIC = "random_naming"
NAMING_NAMES = "names_naming"


def holm_adjust(p_values: pd.Series) -> np.ndarray:
    """Return Holm-adjusted p-values in the original order."""

    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = (total - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def bootstrap_mean_ci(
    values: pd.Series,
    *,
    seed: int,
    repetitions: int = N_BOOTSTRAP,
) -> tuple[float, float]:
    """Percentile CI for a graph-level paired mean difference."""

    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(clean, size=(repetitions, len(clean)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def paired_wilcoxon(values: pd.Series) -> float:
    """Two-sided Wilcoxon p-value, treating all-zero vectors as null."""

    clean = values.dropna().to_numpy(dtype=float)
    nonzero = clean[clean != 0]
    if len(nonzero) == 0:
        return 1.0
    return float(wilcoxon(nonzero, alternative="two-sided").pvalue)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = pd.read_csv(RUNS_FILE)
    audit = pd.read_csv(AUDIT_FILE)
    required_runs = {
        "trial_id",
        "task_id",
        "naming",
        "reward",
        "success",
        "unusable",
    }
    required_audit = {
        "trial_id",
        "row_kendall_tau",
        "same_row_position_fraction",
        "mean_normalized_row_displacement",
        "same_neighbor_order_fraction",
    }
    missing_runs = required_runs.difference(runs.columns)
    missing_audit = required_audit.difference(audit.columns)
    if missing_runs:
        raise ValueError(f"Missing run columns: {sorted(missing_runs)}")
    if missing_audit:
        raise ValueError(f"Missing audit columns: {sorted(missing_audit)}")

    runs = runs[runs["naming"].isin([NAMING_NUMERIC, NAMING_NAMES])].copy()
    runs["task_id"] = runs["task_id"].astype(int)
    duplicate = runs.duplicated(["trial_id", "task_id", "naming"], keep=False)
    if duplicate.any():
        examples = runs.loc[duplicate, ["trial_id", "task_id", "naming"]].head()
        raise ValueError(f"Duplicate graph/task/representation rows:\n{examples}")
    return runs, audit


def matched_pair_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per graph/task with both Numeric and Names outcomes."""

    indexed = runs.set_index(["trial_id", "task_id", "naming"])
    reward = indexed["reward"].unstack("naming")
    success = indexed["success"].unstack("naming")
    complete = reward[[NAMING_NUMERIC, NAMING_NAMES]].notna().all(axis=1)
    pairs = pd.DataFrame(
        {
            "reward_numeric": reward.loc[complete, NAMING_NUMERIC],
            "reward_names": reward.loc[complete, NAMING_NAMES],
            "success_numeric": success.loc[complete, NAMING_NUMERIC],
            "success_names": success.loc[complete, NAMING_NAMES],
        }
    ).reset_index()
    pairs["reward_gap"] = pairs["reward_names"] - pairs["reward_numeric"]
    pairs["success_gap"] = pairs["success_names"] - pairs["success_numeric"]
    pairs["rendering_format"] = np.where(
        pairs["task_id"] % 2 == 0,
        "adjacency_list",
        "incident_sentence",
    )
    return pairs


def serialization_outcome_associations(
    pairs: pd.DataFrame,
    audit: pd.DataFrame,
) -> pd.DataFrame:
    graph_gaps = (
        pairs.groupby("trial_id", as_index=False)
        .agg(
            names_minus_numeric_reward=("reward_gap", "mean"),
            matched_task_pairs=("reward_gap", "size"),
        )
    )
    merged = audit.merge(graph_gaps, on="trial_id", how="inner", validate="one_to_one")

    measures = [
        ("row_kendall_tau", "row-order Kendall tau"),
        ("same_row_position_fraction", "same row-position fraction"),
        (
            "mean_normalized_row_displacement",
            "mean normalized row displacement",
        ),
        ("same_neighbor_order_fraction", "same neighbor-order fraction"),
    ]
    rows: list[dict[str, object]] = []
    for column, label in measures:
        valid = merged[[column, "names_minus_numeric_reward"]].dropna()
        result = spearmanr(
            valid[column],
            valid["names_minus_numeric_reward"],
            alternative="two-sided",
        )
        rows.append(
            {
                "measure": column,
                "measure_label": label,
                "outcome": "matched_graph_mean_names_minus_numeric_reward",
                "spearman_rho": float(result.statistic),
                "p_value": float(result.pvalue),
                "n_graphs": int(len(valid)),
                "min_matched_task_pairs_per_graph": int(
                    merged["matched_task_pairs"].min()
                ),
                "max_matched_task_pairs_per_graph": int(
                    merged["matched_task_pairs"].max()
                ),
            }
        )
    frame = pd.DataFrame(rows)
    frame["holm_p_four_measures"] = holm_adjust(frame["p_value"])
    return frame


def prompt_variant_gaps(pairs: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task_id in range(10):
        task_pairs = pairs[pairs["task_id"] == task_id]
        reward_gap = task_pairs.set_index("trial_id")["reward_gap"]
        success_gap = task_pairs.set_index("trial_id")["success_gap"]
        reward_low, reward_high = bootstrap_mean_ci(
            reward_gap, seed=SEED + task_id
        )
        success_low, success_high = bootstrap_mean_ci(
            success_gap, seed=SEED + 100 + task_id
        )
        subset = runs[runs["task_id"] == task_id]
        by_naming = subset.groupby("naming").agg(
            recorded_calls=("trial_id", "size"),
            unusable_rate=("unusable", "mean"),
            reward_mean=("reward", "mean"),
            success_mean=("success", "mean"),
        )
        rows.append(
            {
                "task_id": task_id,
                "rendering_format": (
                    "adjacency_list" if task_id % 2 == 0 else "incident_sentence"
                ),
                "matched_graphs": int(len(reward_gap)),
                "names_minus_numeric_reward": float(reward_gap.mean()),
                "reward_ci_low": reward_low,
                "reward_ci_high": reward_high,
                "reward_wilcoxon_p": paired_wilcoxon(reward_gap),
                "names_minus_numeric_success": float(success_gap.mean()),
                "success_ci_low": success_low,
                "success_ci_high": success_high,
                "success_wilcoxon_p": paired_wilcoxon(success_gap),
                "numeric_recorded_calls": int(
                    by_naming.loc[NAMING_NUMERIC, "recorded_calls"]
                ),
                "names_recorded_calls": int(
                    by_naming.loc[NAMING_NAMES, "recorded_calls"]
                ),
                "numeric_unusable_rate": float(
                    by_naming.loc[NAMING_NUMERIC, "unusable_rate"]
                ),
                "names_unusable_rate": float(
                    by_naming.loc[NAMING_NAMES, "unusable_rate"]
                ),
            }
        )
    frame = pd.DataFrame(rows)
    frame["reward_holm_p_ten_prompts"] = holm_adjust(frame["reward_wilcoxon_p"])
    frame["success_holm_p_ten_prompts"] = holm_adjust(frame["success_wilcoxon_p"])
    return frame


def rendering_format_gaps(pairs: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    working = runs.copy()
    working["rendering_format"] = np.where(
        working["task_id"] % 2 == 0,
        "adjacency_list",
        "incident_sentence",
    )
    rows: list[dict[str, object]] = []
    formats = ["adjacency_list", "incident_sentence"]
    for format_index, rendering_format in enumerate(formats):
        format_pairs = pairs[pairs["rendering_format"] == rendering_format]
        graph_gaps = format_pairs.groupby("trial_id").agg(
            reward_gap=("reward_gap", "mean"),
            success_gap=("success_gap", "mean"),
            matched_task_pairs=("task_id", "size"),
        )
        reward_gap = graph_gaps["reward_gap"]
        success_gap = graph_gaps["success_gap"]
        reward_low, reward_high = bootstrap_mean_ci(
            reward_gap, seed=SEED + 200 + format_index
        )
        success_low, success_high = bootstrap_mean_ci(
            success_gap, seed=SEED + 300 + format_index
        )
        subset = working[working["rendering_format"] == rendering_format]
        by_naming = subset.groupby("naming").agg(
            recorded_calls=("trial_id", "size"),
            unusable_rate=("unusable", "mean"),
            reward_mean=("reward", "mean"),
            success_mean=("success", "mean"),
        )
        rows.append(
            {
                "rendering_format": rendering_format,
                "task_ids": (
                    "0,2,4,6,8"
                    if rendering_format == "adjacency_list"
                    else "1,3,5,7,9"
                ),
                "matched_graphs": int(len(graph_gaps)),
                "min_matched_task_pairs_per_graph": int(
                    graph_gaps["matched_task_pairs"].min()
                ),
                "max_matched_task_pairs_per_graph": int(
                    graph_gaps["matched_task_pairs"].max()
                ),
                "names_minus_numeric_reward": float(reward_gap.mean()),
                "reward_ci_low": reward_low,
                "reward_ci_high": reward_high,
                "reward_wilcoxon_p": paired_wilcoxon(reward_gap),
                "names_minus_numeric_success": float(success_gap.mean()),
                "success_ci_low": success_low,
                "success_ci_high": success_high,
                "success_wilcoxon_p": paired_wilcoxon(success_gap),
                "numeric_recorded_calls": int(
                    by_naming.loc[NAMING_NUMERIC, "recorded_calls"]
                ),
                "names_recorded_calls": int(
                    by_naming.loc[NAMING_NAMES, "recorded_calls"]
                ),
                "numeric_unusable_rate": float(
                    by_naming.loc[NAMING_NUMERIC, "unusable_rate"]
                ),
                "names_unusable_rate": float(
                    by_naming.loc[NAMING_NAMES, "unusable_rate"]
                ),
            }
        )
    frame = pd.DataFrame(rows)
    frame["reward_holm_p_two_formats"] = holm_adjust(frame["reward_wilcoxon_p"])
    frame["success_holm_p_two_formats"] = holm_adjust(frame["success_wilcoxon_p"])
    return frame


def validate_outputs(
    associations: pd.DataFrame,
    prompt_gaps: pd.DataFrame,
    format_gaps: pd.DataFrame,
) -> None:
    """Fail loudly if the stored-data design or calculations drift."""

    if len(associations) != 4:
        raise AssertionError(f"Expected four serialization measures, got {len(associations)}")
    if set(associations["n_graphs"]) != {90}:
        raise AssertionError("Serialization associations must use all 90 graphs")
    if set(associations["min_matched_task_pairs_per_graph"]) != {7}:
        raise AssertionError("Expected at least seven matched prompt pairs per graph")
    if set(associations["max_matched_task_pairs_per_graph"]) != {10}:
        raise AssertionError("Expected at most ten matched prompt pairs per graph")
    if not np.isfinite(associations["spearman_rho"]).all():
        raise AssertionError("Non-finite serialization association")
    if len(prompt_gaps) != 10 or set(prompt_gaps["task_id"]) != set(range(10)):
        raise AssertionError("Expected one diagnostic row for each task ID 0--9")
    if not (prompt_gaps["names_minus_numeric_reward"] < 0).all():
        raise AssertionError("Expected negative reward point estimates for all ten prompts")
    if set(format_gaps["rendering_format"]) != {
        "adjacency_list",
        "incident_sentence",
    }:
        raise AssertionError("Expected exactly two rendering formats")
    if set(format_gaps["matched_graphs"]) != {90}:
        raise AssertionError("Each format comparison must use all 90 graph means")
    if not (format_gaps["names_minus_numeric_reward"] < 0).all():
        raise AssertionError("Expected negative reward point estimates in both formats")

    expected_rhos = np.array(
        [-0.009950392422132404, 0.0777892918671425,
         0.042440810874455996, 0.12508287986001793]
    )
    np.testing.assert_allclose(
        associations["spearman_rho"].to_numpy(), expected_rhos, atol=1e-12, rtol=0
    )
    expected_format_gaps = {
        "adjacency_list": -0.1188234126984127,
        "incident_sentence": -0.13281547619047618,
    }
    for row in format_gaps.itertuples():
        np.testing.assert_allclose(
            row.names_minus_numeric_reward,
            expected_format_gaps[row.rendering_format],
            atol=1e-12,
            rtol=0,
        )


def write_summary(
    output_dir: Path,
    associations: pd.DataFrame,
    prompt_gaps: pd.DataFrame,
    format_gaps: pd.DataFrame,
) -> None:
    prompt_min = 100 * prompt_gaps["names_minus_numeric_reward"].min()
    prompt_max = 100 * prompt_gaps["names_minus_numeric_reward"].max()
    formats = format_gaps.set_index("rendering_format")
    adjacency = formats.loc["adjacency_list"]
    incident = formats.loc["incident_sentence"]
    association_lines = "\n".join(
        f"- {row.measure_label}: rho={row.spearman_rho:.3f}, "
        f"raw p={row.p_value:.3f}, Holm p={row.holm_p_four_measures:.3f}."
        for row in associations.itertuples()
    )
    text = f"""# Neutral-serialization robustness diagnostics

These are secondary stored-data diagnostics. They do not make new model calls,
do not hold a neutral printed order fixed across label classes, and therefore do
not identify a label-only causal effect. All reward contrasts are first matched
by graph and task description.

## Reordering magnitude and graph-level reward gap

Across 90 graphs, none of the four measured amounts of Numeric--Names
reordering was associated with the matched graph-mean Names-minus-Numeric
reward gap:

{association_lines}

The tests are exploratory and have limited power for small or non-monotone
effects. They support the narrower statement that larger measured reorderings
did not accompany larger observed penalties. Together with the existing
aligned-order and static-assignment controls, the available evidence does not
indicate that incidental solution-neutral reordering is a critical driver of
the representation effect.

## Prompt-wording consistency

The paired reward point estimate was negative for all ten task descriptions,
ranging from {prompt_min:.1f} to {prompt_max:.1f} percentage points. Individual
prompt rows, matched graph counts, bootstrap intervals, and no-usable-path rates
are in `neutral_prompt_variant_gaps.csv`.

## Rendering-format consistency

- Adjacency-list prompts: matched reward gap
  {100 * adjacency.names_minus_numeric_reward:.1f} points; Names no-usable-path
  rate {100 * adjacency.names_unusable_rate:.1f}%.
- Incident-sentence prompts: matched reward gap
  {100 * incident.names_minus_numeric_reward:.1f} points; Names no-usable-path
  rate {100 * incident.names_unusable_rate:.1f}%.
- Numeric recorded responses had a 0% no-usable-path rate in both formats.

The two formats are determined by task-description parity and are not an
independently randomized formatting intervention. The result therefore shows
consistency across the two stored renderings, not a causal format comparison.
"""
    (output_dir / "neutral_serialization_robustness_summary.md").write_text(
        text, encoding="utf-8"
    )


def run(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs, audit = load_inputs()
    pairs = matched_pair_table(runs)
    associations = serialization_outcome_associations(pairs, audit)
    prompt_gaps = prompt_variant_gaps(pairs, runs)
    format_gaps = rendering_format_gaps(pairs, runs)
    validate_outputs(associations, prompt_gaps, format_gaps)

    associations.to_csv(
        output_dir / "neutral_serialization_outcome_associations.csv", index=False
    )
    prompt_gaps.to_csv(output_dir / "neutral_prompt_variant_gaps.csv", index=False)
    format_gaps.to_csv(output_dir / "neutral_rendering_format_gaps.csv", index=False)
    write_summary(output_dir, associations, prompt_gaps, format_gaps)
    return associations, prompt_gaps, format_gaps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Directory for CSV and Markdown outputs.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in design and numerical checks and print a PASS summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    associations, prompt_gaps, format_gaps = run(args.output_dir)
    if args.self_test:
        print("PASS: neutral-serialization robustness diagnostics")
        print(f"  serialization measures: {len(associations)} over 90 graphs")
        print(
            "  negative prompt-level reward point estimates: "
            f"{int((prompt_gaps['names_minus_numeric_reward'] < 0).sum())}/10"
        )
        print(f"  rendering formats: {len(format_gaps)} over 90 graph means each")
        print("  all contrasts matched by graph and task description")


if __name__ == "__main__":
    main()
