"""Audit the names-associated failure to emit a path.

The main GPT-4.1 rerun and the cross-model order controls were collected by
different generations of the runner. This script therefore distinguishes:

1. explicit length-limit failures retained as rows;
2. completed rows;
3. expected graph × prompt attempts absent from the stored files.

No model calls are made.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest, fisher_exact, spearmanr

from analysis.mechanism_experiments.run import holm_adjust


NAMINGS = ("random_naming", "names_naming")


def main_attempt_audit() -> pd.DataFrame:
    base = (
        ROOT
        / "results"
        / "gpt-4.1-2025-04-14"
        / "CoTStrategy"
    )
    graph_ids = sorted(
        path.stem
        for path in (
            ROOT
            / "experiment"
            / "task"
            / "thinkahead_maps"
            / "exp_maps"
            / "original_naming"
        ).glob("*.json")
    )
    expected = pd.MultiIndex.from_product(
        [graph_ids, range(10), NAMINGS],
        names=["trial_id", "task_id", "naming"],
    ).to_frame(index=False)
    rows: list[dict] = []
    for naming in NAMINGS:
        for task_id in range(10):
            path = (
                base
                / naming
                / "sorted_nodes_sorted_edges"
                / "ids"
                / str(task_id)
                / "results.csv"
            )
            raw = pd.read_csv(path)
            for _, run in raw.iterrows():
                finish_reason = (
                    str(run["finish_reason"])
                    if "finish_reason" in raw
                    and isinstance(run.get("finish_reason"), str)
                    else ""
                )
                config = str(run.get("model_config", ""))
                match = re.search(r"'max_tokens':\s*(\d+)", config)
                rows.append(
                    {
                        "trial_id": run["trialID"],
                        "task_id": task_id,
                        "naming": naming,
                        "recorded": 1.0,
                        "completed": float(isinstance(run.get("path"), str)),
                        "explicit_length_failure": float(
                            finish_reason == "length"
                        ),
                        "max_tokens": (
                            float(match.group(1)) if match else np.nan
                        ),
                    }
                )
    observed = pd.DataFrame(rows)
    attempts = expected.merge(
        observed,
        on=["trial_id", "task_id", "naming"],
        how="left",
        validate="one_to_one",
    )
    attempts["recorded"] = attempts["recorded"].fillna(0.0)
    attempts["completed"] = attempts["completed"].fillna(0.0)
    attempts["explicit_length_failure"] = attempts[
        "explicit_length_failure"
    ].fillna(0.0)
    attempts["unrecorded"] = 1.0 - attempts["recorded"]
    return attempts


def attempt_summaries(attempts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    naming = (
        attempts.groupby("naming", as_index=False)
        .agg(
            expected=("trial_id", "size"),
            recorded=("recorded", "sum"),
            completed=("completed", "sum"),
            explicit_length_failures=("explicit_length_failure", "sum"),
            unrecorded=("unrecorded", "sum"),
            max_tokens=("max_tokens", "max"),
        )
    )
    names = attempts[attempts["naming"] == "names_naming"]
    task = (
        names.groupby("task_id", as_index=False)
        .agg(
            expected=("trial_id", "size"),
            recorded=("recorded", "sum"),
            explicit_length_failures=("explicit_length_failure", "sum"),
            unrecorded=("unrecorded", "sum"),
        )
    )
    task["confirmed_failure_rate"] = (
        task["explicit_length_failures"] / task["expected"]
    )
    return naming, task


def graph_concentration(attempts: pd.DataFrame) -> pd.DataFrame:
    names = attempts[attempts["naming"] == "names_naming"]
    return (
        names.groupby("trial_id", as_index=False)
        .agg(
            confirmed_failures=("explicit_length_failure", "sum"),
            unrecorded=("unrecorded", "sum"),
        )
        .sort_values(["confirmed_failures", "trial_id"], ascending=[False, True])
    )


def completed_length_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    prefixes = pd.read_csv(RESULTS / "early_prefix_features.csv").drop_duplicates(
        ["trial_id", "task_id", "naming"]
    )
    temporal = pd.read_csv(RESULTS / "temporal_run_features.csv")
    merged = temporal.merge(
        prefixes[
            ["trial_id", "task_id", "naming", "total_reasoning_tokens"]
        ],
        on=["trial_id", "task_id", "naming"],
        validate="one_to_one",
    )
    rows: list[dict] = []
    associations: list[dict] = []
    for naming, data in merged.groupby("naming"):
        quantiles = data["total_reasoning_tokens"].quantile(
            [0.5, 0.9, 0.95, 0.99, 1.0]
        )
        rows.append(
            {
                "naming": naming,
                "n_completed": len(data),
                "mean_tokens": data["total_reasoning_tokens"].mean(),
                "median_tokens": quantiles.loc[0.5],
                "p90_tokens": quantiles.loc[0.9],
                "p95_tokens": quantiles.loc[0.95],
                "p99_tokens": quantiles.loc[0.99],
                "max_tokens_observed": quantiles.loc[1.0],
            }
        )
        for metric in ("candidate_count", "sustained_loop", "any_recurrence"):
            test = spearmanr(
                data["total_reasoning_tokens"],
                data[metric],
                nan_policy="omit",
            )
            associations.append(
                {
                    "naming": naming,
                    "metric": metric,
                    "spearman_rho": test.statistic,
                    "nominal_p": test.pvalue,
                    "n_completed": len(data),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(associations)


def cross_model_alignment_rescue() -> pd.DataFrame:
    runs = pd.read_csv(RESULTS / "cross_model_sequential_runs.csv")
    rows: list[dict] = []
    for model in ("gpt-4o-2024-08-06", "llama3"):
        for naming in NAMINGS:
            data = runs[
                (runs["model"] == model)
                & (runs["naming"] == naming)
                & runs["order_code"].isin(["SO", "OO"])
            ]
            wide = data.pivot(
                index="trial_id",
                columns="order_code",
                values="length_failure",
            ).dropna()
            resolved = int(((wide["SO"] == 1) & (wide["OO"] == 0)).sum())
            introduced = int(((wide["SO"] == 0) & (wide["OO"] == 1)).sum())
            discordant = resolved + introduced
            p_value = (
                binomtest(
                    min(resolved, introduced),
                    discordant,
                    0.5,
                    alternative="two-sided",
                ).pvalue
                if discordant
                else 1.0
            )
            rows.append(
                {
                    "model": model,
                    "naming": naming,
                    "n_paired_graphs": len(wide),
                    "sorted_node_aligned_edge_failure_rate": wide["SO"].mean(),
                    "fully_aligned_failure_rate": wide["OO"].mean(),
                    "aligned_node_difference": (
                        wide["OO"] - wide["SO"]
                    ).mean(),
                    "failures_resolved": resolved,
                    "failures_introduced": introduced,
                    "exact_mcnemar_p": p_value,
                }
            )
    result = pd.DataFrame(rows)
    result["holm_p_four_tests"] = holm_adjust(result["exact_mcnemar_p"])
    return result


def make_figure(
    naming: pd.DataFrame,
    graphs: pd.DataFrame,
    rescue: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.7))
    table = naming.set_index("naming").loc[
        ["random_naming", "names_naming"]
    ]
    x = np.arange(2)
    complete = table["completed"] / table["expected"]
    failed = table["explicit_length_failures"] / table["expected"]
    missing = table["unrecorded"] / table["expected"]
    axes[0].bar(x, complete, color="#4C78A8", label="Completed")
    axes[0].bar(x, failed, bottom=complete, color="#F58518", label="Length")
    axes[0].bar(
        x,
        missing,
        bottom=complete + failed,
        color="#B8B8B8",
        label="Unrecorded",
    )
    axes[0].set_xticks(x, ["Numeric", "Names"])
    axes[0].set_ylabel("Fraction of 900 expected attempts")
    axes[0].set_title("A  Main GPT-4.1 accounting", loc="left")
    axes[0].legend(frameon=False, fontsize=8)

    for model, marker in (
        ("gpt-4o-2024-08-06", "o"),
        ("llama3", "s"),
    ):
        for naming_value, color, linestyle in (
            ("random_naming", "#4C78A8", "--"),
            ("names_naming", "#F58518", "-"),
        ):
            row = rescue[
                (rescue["model"] == model)
                & (rescue["naming"] == naming_value)
            ].iloc[0]
            axes[1].plot(
                [0, 1],
                [
                    row["sorted_node_aligned_edge_failure_rate"],
                    row["fully_aligned_failure_rate"],
                ],
                marker=marker,
                linestyle=linestyle,
                color=color,
                label=(
                    f"{'GPT-4o' if model.startswith('gpt') else 'Llama 3'} / "
                    f"{'numeric' if naming_value == 'random_naming' else 'names'}"
                ),
            )
    axes[1].set_xticks([0, 1], ["Sorted rows", "Aligned rows"])
    axes[1].set_ylabel("Length-failure probability")
    axes[1].set_title("B  Equal-budget external-cue rescue", loc="left")
    axes[1].legend(frameon=False, fontsize=7)

    counts = graphs["confirmed_failures"].value_counts().sort_index()
    axes[2].bar(counts.index, counts.values, color="#6F4E7C")
    axes[2].set_xlabel("Confirmed failures across 10 wordings")
    axes[2].set_ylabel("Number of graphs")
    axes[2].set_title("C  Failure is distributed", loc="left")
    axes[2].set_xticks(range(int(graphs["confirmed_failures"].max()) + 1))

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "production_collapse.pdf", bbox_inches="tight")
    fig.savefig(
        ROOT / "AAAI_CoT_Latex" / "Figures" / "production_collapse.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        RESULTS / "production_collapse.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(
    attempts: pd.DataFrame,
    naming: pd.DataFrame,
    task: pd.DataFrame,
    graphs: pd.DataFrame,
    length: pd.DataFrame,
    associations: pd.DataFrame,
    rescue: pd.DataFrame,
) -> None:
    table = naming.set_index("naming")
    recorded_p = fisher_exact(
        [
            [
                table.loc["names_naming", "explicit_length_failures"],
                table.loc["names_naming", "completed"],
            ],
            [
                table.loc["random_naming", "explicit_length_failures"],
                table.loc["random_naming", "completed"],
            ],
        ]
    ).pvalue
    conservative_p = fisher_exact([[100, 800], [12, 888]]).pvalue
    graph_counts = graphs["confirmed_failures"].value_counts().sort_index()
    lines = [
        "# Production-collapse audit",
        "",
        "## Main GPT-4.1 attempt accounting",
        "",
        f"- Numeric: expected 900, recorded "
        f"{int(table.loc['random_naming', 'recorded'])}, completed "
        f"{int(table.loc['random_naming', 'completed'])}, explicit length "
        f"failures {int(table.loc['random_naming', 'explicit_length_failures'])}, "
        f"unrecorded {int(table.loc['random_naming', 'unrecorded'])}, historical "
        f"budget {int(table.loc['random_naming', 'max_tokens']):,} tokens.",
        f"- Names: expected 900, recorded "
        f"{int(table.loc['names_naming', 'recorded'])}, completed "
        f"{int(table.loc['names_naming', 'completed'])}, explicit length "
        f"failures {int(table.loc['names_naming', 'explicit_length_failures'])}, "
        f"unrecorded {int(table.loc['names_naming', 'unrecorded'])}, budget "
        f"{int(table.loc['names_naming', 'max_tokens']):,} tokens.",
        "",
        f"Among recorded rows, Fisher p={recorded_p:.3g}. Even the conservative",
        "worst case that treats all 12 unrecorded numeric attempts as failures",
        f"and both unrecorded names attempts as nonfailures gives Fisher "
        f"p={conservative_p:.3g}. Thus the asymmetry is robust, but '0% numeric'",
        "must be qualified as zero explicit failures among recorded rows.",
        "",
        "## Distribution",
        "",
        f"Confirmed names failures occur on "
        f"{int((graphs['confirmed_failures'] > 0).sum())}/90 graphs; the maximum",
        f"is {int(graphs['confirmed_failures'].max())}/10 prompt wordings for one",
        "graph. Counts of graphs by number of failures: "
        + ", ".join(f"{int(k)}→{int(v)}" for k, v in graph_counts.items())
        + ".",
        "",
        "Failure rates vary across prompt wording and increase with graph size;",
        "see `production_collapse_by_task.csv` and the run-level attempt table.",
        "",
        "## Completed-trace length and recurrence",
        "",
    ]
    for _, row in length.iterrows():
        lines.append(
            f"- {row['naming']}: n={int(row['n_completed'])}, mean "
            f"{row['mean_tokens']:.0f}, p99 {row['p99_tokens']:.0f}, maximum "
            f"{row['max_tokens_observed']:.0f} reasoning tokens."
        )
    for _, row in associations.iterrows():
        lines.append(
            f"- {row['naming']} length versus {row['metric']}: "
            f"rho={row['spearman_rho']:.3f}, nominal p={row['nominal_p']:.3g}."
        )
    lines.extend(
        [
            "",
            "Long completed traces are strongly associated with more candidate",
            "events and recurrence in both encodings. This is a generic production",
            "dynamic, while names greatly increase the probability of reaching the",
            "20,000-token censoring boundary.",
            "",
            "## Cross-model node-alignment rescue",
            "",
            "GPT-4o and Llama 3 used equal 15,000-token budgets in the SO and OO",
            "cells below. SO has sorted node rows and aligned neighbors; OO aligns",
            "both. The comparison therefore isolates adding aligned node rows while",
            "holding neighbor order aligned.",
            "",
        ]
    )
    for _, row in rescue.iterrows():
        lines.append(
            f"- {row['model']} / {row['naming']}: "
            f"{row['sorted_node_aligned_edge_failure_rate']:.1%} → "
            f"{row['fully_aligned_failure_rate']:.1%}, difference "
            f"{row['aligned_node_difference']:+.1%}, "
            f"Holm p={row['holm_p_four_tests']:.3g}."
        )
    lines.extend(
        [
            "",
            "The reduction is individually multiplicity-robust for names in both",
            "models. Numeric reductions have the same direction but are not",
            "individually robust after correcting the four tests. This makes the",
            "production-collapse phenomenon less GPT-4.1-specific and shows that",
            "external node-order cues can prevent it.",
            "",
            "## Critical observability limit",
            "",
            "The runner received the truncated response text but `_failed_result`",
            "stored `reasoning=\"\"`; the original 100 partial traces are therefore",
            "not recoverable from the result files. Their internal looping cannot",
            "be directly verified. They should be described as confirmed runaway",
            "generation/termination failures, with recurrence as a supported but",
            "unverified explanation.",
        ]
    )
    (RESULTS / "production_collapse_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    attempts = main_attempt_audit()
    naming, task = attempt_summaries(attempts)
    graphs = graph_concentration(attempts)
    length, associations = completed_length_summary()
    rescue = cross_model_alignment_rescue()
    attempts.to_csv(RESULTS / "production_collapse_attempts.csv", index=False)
    naming.to_csv(RESULTS / "production_collapse_by_naming.csv", index=False)
    task.to_csv(RESULTS / "production_collapse_by_task.csv", index=False)
    graphs.to_csv(RESULTS / "production_collapse_by_graph.csv", index=False)
    length.to_csv(RESULTS / "production_collapse_lengths.csv", index=False)
    associations.to_csv(
        RESULTS / "production_collapse_length_associations.csv",
        index=False,
    )
    rescue.to_csv(
        RESULTS / "production_collapse_cross_model_rescue.csv",
        index=False,
    )
    make_figure(naming, graphs, rescue)
    write_report(
        attempts,
        naming,
        task,
        graphs,
        length,
        associations,
        rescue,
    )
    print(f"Wrote production-collapse audit to {RESULTS}")


if __name__ == "__main__":
    main()
