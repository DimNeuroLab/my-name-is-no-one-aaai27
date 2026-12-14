"""Build a compact paper-candidate figure from completed analysis outputs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    gaps = pd.read_csv(RESULTS / "order_control_representation_gaps.csv")
    comparisons = pd.read_csv(RESULTS / "trace_comparisons.csv")
    graph = pd.read_csv(RESULTS / "trace_graph_level.csv")
    runs = pd.read_csv(RESULTS / "llm_run_outcomes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))

    reward_gaps = (
        gaps[gaps["outcome"] == "reward"]
        .set_index("order_code")
        .loc[["SS", "SO", "OS", "OO"]]
    )
    x = np.arange(4)
    value = 100 * reward_gaps["estimate"]
    axes[0].errorbar(
        x,
        value,
        yerr=np.vstack(
            [
                100 * (reward_gaps["estimate"] - reward_gaps["bootstrap_ci_low"]),
                100 * (reward_gaps["bootstrap_ci_high"] - reward_gaps["estimate"]),
            ]
        ),
        fmt="o-",
        color="#6F4E7C",
        capsize=3,
        linewidth=1.8,
    )
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(
        x,
        ["Sorted /\nsorted", "Sorted /\naligned", "Aligned /\nsorted", "Aligned /\naligned"],
    )
    axes[0].set_ylabel("Names − numeric reward (pp)")
    axes[0].set_title("A  Representation × serialization", loc="left")

    metrics = [
        ("candidate_repetition_fraction", "Candidate\nrecurrence"),
        ("candidate_churn", "Candidate\nchange"),
        ("commitment_position", "Commitment\nposition"),
        ("invalid_candidate_fraction", "Invalid\ncandidates"),
    ]
    selected = comparisons.set_index("metric")
    x = np.arange(len(metrics))
    width = 0.35
    numeric = [selected.loc[metric, "numeric_mean"] for metric, _ in metrics]
    names = [selected.loc[metric, "names_mean"] for metric, _ in metrics]
    axes[1].bar(
        x - width / 2, numeric, width, label="Numeric", color="#4C78A8"
    )
    axes[1].bar(
        x + width / 2, names, width, label="Names", color="#F58518"
    )
    axes[1].set_xticks(x, [label for _, label in metrics])
    axes[1].set_ylim(0, 0.82)
    axes[1].set_ylabel("Mean proportion / normalized position")
    axes[1].set_title("B  Sequential trace dynamics", loc="left")
    axes[1].legend(frameon=False, ncol=2, loc="upper right")

    reward = runs.pivot_table(
        index="trial_id", columns="naming", values="reward", aggfunc="mean"
    )
    reward["reward_difference"] = (
        reward["names_naming"] - reward["random_naming"]
    )
    scatter = graph[
        ["trial_id", "candidate_repetition_fraction_difference"]
    ].merge(reward[["reward_difference"]], left_on="trial_id", right_index=True)
    axes[2].scatter(
        scatter["candidate_repetition_fraction_difference"],
        scatter["reward_difference"],
        color="#54A24B",
        alpha=0.72,
        s=27,
        edgecolor="white",
        linewidth=0.3,
    )
    coefficients = np.polyfit(
        scatter["candidate_repetition_fraction_difference"],
        scatter["reward_difference"],
        deg=1,
    )
    line_x = np.linspace(
        scatter["candidate_repetition_fraction_difference"].min(),
        scatter["candidate_repetition_fraction_difference"].max(),
        100,
    )
    axes[2].plot(line_x, np.polyval(coefficients, line_x), color="#2D6A2E")
    rho = spearmanr(
        scatter["candidate_repetition_fraction_difference"],
        scatter["reward_difference"],
    ).statistic
    axes[2].text(
        0.04,
        0.06,
        rf"Spearman $\rho$ = {rho:.2f}",
        transform=axes[2].transAxes,
    )
    axes[2].axhline(0, color="black", linewidth=0.6, alpha=0.5)
    axes[2].axvline(0, color="black", linewidth=0.6, alpha=0.5)
    axes[2].set_xlabel("Names − numeric candidate recurrence")
    axes[2].set_ylabel("Names − numeric reward")
    axes[2].set_title("C  Recurrence tracks reward loss", loc="left")

    fig.tight_layout()
    fig.savefig(RESULTS / "mechanism_paper_candidate.pdf", bbox_inches="tight")
    fig.savefig(
        RESULTS / "mechanism_paper_candidate.png", dpi=220, bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Wrote {RESULTS / 'mechanism_paper_candidate.pdf'}")


if __name__ == "__main__":
    main()
