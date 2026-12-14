"""Analyze existing graph-order controls without making new model calls.

The repository contains one common task wording (task 1) for the 2 × 2
node-order/neighbor-order manipulation under both numeric and names labels.
This script independently re-scores those stored paths and tests whether
solution-aligned serialization attenuates the representation gap.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.mechanism_experiments.audit import (
    independently_score,
    map_constraints,
)
from analysis.mechanism_experiments.run import (
    bootstrap_mean_ci,
    holm_adjust,
    stable_seed,
)


SEED = 20_260_723
NAMINGS = ("random_naming", "names_naming")
ORDERS = {
    "sorted_nodes_sorted_edges": ("sorted", "sorted", "SS"),
    "sorted_nodes_optimal_ordered_edges": ("sorted", "optimal", "SO"),
    "optimal_ordered_nodes_sorted_edges": ("optimal", "sorted", "OS"),
    "optimal_ordered_nodes_optimal_ordered_edges": ("optimal", "optimal", "OO"),
}


def load_and_audit() -> pd.DataFrame:
    base = ROOT / "results" / "gpt-4.1-2025-04-14" / "CoTStrategy"
    rows: list[dict] = []
    reward_mismatches = 0
    success_mismatches = 0
    for naming in NAMINGS:
        for order, (node_order, edge_order, code) in ORDERS.items():
            condition = base / naming / order / "ids" / "1"
            analysis = pd.read_csv(condition / "path_analysis_results.csv")
            raw = pd.read_csv(condition / "results.csv").rename(
                columns={"trialID": "TrialID"}
            )
            merged = analysis.merge(
                raw[["TrialID", "path"]],
                on="TrialID",
                how="left",
                validate="one_to_one",
            )
            for _, record in merged.iterrows():
                reward, success, malformed = independently_score(
                    record["path"], *map_constraints(record["TrialID"], naming)
                )
                stored_reward = (
                    float(
                        record[
                            "percentage_total_rewards_collected_in_valid_segment"
                        ]
                    )
                    / 100.0
                )
                stored_success = float(
                    bool(record["task_completed_successfully"])
                )
                reward_mismatches += int(abs(reward - stored_reward) > 1e-9)
                success_mismatches += int(success != stored_success)
                rows.append(
                    {
                        "trial_id": record["TrialID"],
                        "naming": naming,
                        "order": order,
                        "node_order": node_order,
                        "edge_order": edge_order,
                        "order_code": code,
                        "reward": reward,
                        "success": success,
                        "unusable": float(malformed),
                    }
                )
    frame = pd.DataFrame(rows)
    if reward_mismatches or success_mismatches:
        raise ValueError(
            f"Independent scoring mismatch: rewards={reward_mismatches}, "
            f"successes={success_mismatches}"
        )
    return frame


def paired_test(values: pd.Series, name: str) -> dict:
    clean = values.dropna()
    low, high = bootstrap_mean_ci(
        clean, seed=stable_seed(SEED, "order_controls", name)
    )
    nonzero = clean[np.abs(clean) > 1e-12]
    p_value = float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    return {
        "estimate": clean.mean(),
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
        "wilcoxon_p": p_value,
        "n_graphs": len(clean),
    }


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(
            ["naming", "node_order", "edge_order", "order_code"], as_index=False
        )
        .agg(
            n_runs=("trial_id", "size"),
            reward=("reward", "mean"),
            success=("success", "mean"),
            unusable=("unusable", "mean"),
        )
        .sort_values(["naming", "order_code"])
    )


def representation_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for outcome in ("reward", "success"):
        for order, (_, _, code) in ORDERS.items():
            wide = frame[frame["order"] == order].pivot(
                index="trial_id", columns="naming", values=outcome
            )
            difference = wide["names_naming"] - wide["random_naming"]
            rows.append(
                {
                    "outcome": outcome,
                    "contrast": f"names_minus_numeric_{code}",
                    "order_code": code,
                    **paired_test(difference, f"{outcome}_{code}"),
                }
            )
    result = pd.DataFrame(rows)
    for outcome in ("reward", "success"):
        mask = result["outcome"] == outcome
        result.loc[mask, "holm_p_four_order_gaps"] = holm_adjust(
            result.loc[mask, "wilcoxon_p"]
        )
    return result


def factorial_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    wide = frame.pivot(
        index="trial_id",
        columns=["naming", "node_order", "edge_order"],
        values=["reward", "success"],
    ).dropna()
    rows: list[dict] = []
    for outcome in ("reward", "success"):
        for naming in NAMINGS:
            # Main effects average over the other ordering factor.
            node_effect = (
                (
                    wide[(outcome, naming, "optimal", "sorted")]
                    - wide[(outcome, naming, "sorted", "sorted")]
                )
                + (
                    wide[(outcome, naming, "optimal", "optimal")]
                    - wide[(outcome, naming, "sorted", "optimal")]
                )
            ) / 2
            edge_effect = (
                (
                    wide[(outcome, naming, "sorted", "optimal")]
                    - wide[(outcome, naming, "sorted", "sorted")]
                )
                + (
                    wide[(outcome, naming, "optimal", "optimal")]
                    - wide[(outcome, naming, "optimal", "sorted")]
                )
            ) / 2
            for contrast_name, values in (
                ("optimal_node_main_effect", node_effect),
                ("optimal_edge_main_effect", edge_effect),
            ):
                rows.append(
                    {
                        "outcome": outcome,
                        "naming": naming,
                        "contrast": contrast_name,
                        **paired_test(
                            values, f"{outcome}_{naming}_{contrast_name}"
                        ),
                    }
                )

        baseline_gap = (
            wide[(outcome, "names_naming", "sorted", "sorted")]
            - wide[(outcome, "random_naming", "sorted", "sorted")]
        )
        aligned_gap = (
            wide[(outcome, "names_naming", "optimal", "optimal")]
            - wide[(outcome, "random_naming", "optimal", "optimal")]
        )
        attenuation = aligned_gap - baseline_gap
        rows.append(
            {
                "outcome": outcome,
                "naming": "difference_in_differences",
                "contrast": "gap_attenuation_SS_to_OO",
                **paired_test(attenuation, f"{outcome}_gap_attenuation"),
            }
        )
    result = pd.DataFrame(rows)
    result["holm_p_factorial_family"] = holm_adjust(result["wilcoxon_p"])
    return result


def make_figure(gaps: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    order = ["SS", "SO", "OS", "OO"]
    labels = ["Sorted / sorted", "Sorted / aligned", "Aligned / sorted", "Aligned / aligned"]
    for axis, outcome, scale in zip(
        axes, ("reward", "success"), (100.0, 100.0)
    ):
        data = gaps[gaps["outcome"] == outcome].set_index("order_code").loc[order]
        values = data["estimate"] * scale
        low = (data["estimate"] - data["bootstrap_ci_low"]) * scale
        high = (data["bootstrap_ci_high"] - data["estimate"]) * scale
        axis.errorbar(
            np.arange(4),
            values,
            yerr=np.vstack([low, high]),
            fmt="o-",
            capsize=3,
            color="#6F4E7C",
        )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(4), labels, rotation=25, ha="right")
        axis.set_ylabel(f"Names − numeric {outcome} (pp)")
        axis.set_title(f"Representation gap: {outcome}")
    fig.tight_layout()
    fig.savefig(RESULTS / "order_control_representation_gap.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    gaps: pd.DataFrame,
    contrasts: pd.DataFrame,
) -> None:
    gap = gaps.set_index(["outcome", "order_code"])
    contrast = contrasts.set_index(["outcome", "naming", "contrast"])

    def gap_line(outcome: str, code: str) -> str:
        row = gap.loc[(outcome, code)]
        return (
            f"{code}: {100 * row['estimate']:+.1f} pp, 95% CI "
            f"[{100 * row['bootstrap_ci_low']:+.1f}, "
            f"{100 * row['bootstrap_ci_high']:+.1f}], Holm "
            f"p={row['holm_p_four_order_gaps']:.3f}"
        )

    def contrast_line(outcome: str, naming: str, name: str) -> str:
        row = contrast.loc[(outcome, naming, name)]
        return (
            f"{100 * row['estimate']:+.1f} pp, 95% CI "
            f"[{100 * row['bootstrap_ci_low']:+.1f}, "
            f"{100 * row['bootstrap_ci_high']:+.1f}], Holm "
            f"p={row['holm_p_factorial_family']:.3f}"
        )

    report = f"""# Existing serialization-order controls

## Design and audit

This analysis uses the already-stored task-1 GPT-4.1 CoT runs in all eight
cells of representation (numeric/names) × node order (sorted/solution-aligned)
× neighbor order (sorted/solution-aligned). It makes no model calls.
All {len(frame):,} available paths were independently re-scored against their
map JSON; reward and success matched the stored evaluator for every run.
Complete factorial contrasts use
{int(contrasts['n_graphs'].min())} graphs with all eight cells.

`SS`, `SO`, `OS`, and `OO` denote node/neighbor order, with `S` for sorted and
`O` for solution-aligned.

## Representation gap by serialization

Reward (names minus numeric):

- {gap_line('reward', 'SS')}
- {gap_line('reward', 'SO')}
- {gap_line('reward', 'OS')}
- {gap_line('reward', 'OO')}

Success (names minus numeric):

- {gap_line('success', 'SS')}
- {gap_line('success', 'SO')}
- {gap_line('success', 'OS')}
- {gap_line('success', 'OO')}

Moving from fully sorted to fully solution-aligned serialization attenuated
the reward gap by
{contrast_line('reward', 'difference_in_differences', 'gap_attenuation_SS_to_OO')}
and the success gap by
{contrast_line('success', 'difference_in_differences', 'gap_attenuation_SS_to_OO')}.

## Main order effects

For numeric labels, the solution-aligned node-order main effect on reward was
{contrast_line('reward', 'random_naming', 'optimal_node_main_effect')}; the
aligned-neighbor main effect was
{contrast_line('reward', 'random_naming', 'optimal_edge_main_effect')}.

For names, the corresponding node-order effect was
{contrast_line('reward', 'names_naming', 'optimal_node_main_effect')}; the
neighbor-order effect was
{contrast_line('reward', 'names_naming', 'optimal_edge_main_effect')}.

## Interpretation

The representation penalty is conditional on serialization: it is largest
when both rows and neighbors are sorted by the arbitrary labels and becomes
small when serialization is explicitly aligned with the solution. Because
solution-aligned order supplies a strong path cue, this does not prove that
sorting alone *causes* the baseline penalty. It does show that label form is
not an invariant bottleneck and that external sequence order can largely
rescue the name representation.
"""
    (RESULTS / "order_control_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame = load_and_audit()
    summary = condition_summary(frame)
    gaps = representation_gaps(frame)
    contrasts = factorial_contrasts(frame)
    frame.to_csv(RESULTS / "order_control_runs.csv", index=False)
    summary.to_csv(RESULTS / "order_control_condition_summary.csv", index=False)
    gaps.to_csv(RESULTS / "order_control_representation_gaps.csv", index=False)
    contrasts.to_csv(RESULTS / "order_control_factorial_contrasts.csv", index=False)
    make_figure(gaps)
    write_report(frame, summary, gaps, contrasts)
    print(f"Wrote existing-order controls to {RESULTS}")


if __name__ == "__main__":
    main()
