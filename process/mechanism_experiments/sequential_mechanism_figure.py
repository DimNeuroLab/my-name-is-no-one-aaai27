"""Build the paper-candidate figure for the sequential-recurrence result."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NAMINGS = (
    ("random_naming", "#4C78A8", "Numeric"),
    ("names_naming", "#F58518", "Names"),
)
ORDER = ["SS", "SO", "OS", "OO"]
ORDER_LABELS = [
    "Sorted /\nsorted",
    "Sorted /\naligned",
    "Aligned /\nsorted",
    "Aligned /\naligned",
]


def main() -> None:
    order_summary = pd.read_csv(RESULTS / "order_trace_condition_summary.csv")
    fixed = pd.read_csv(RESULTS / "fixed_prefix_representation_comparisons.csv")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.7, 3.75),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.1]},
    )
    x = np.arange(4)
    for naming, color, label in NAMINGS:
        data = (
            order_summary[order_summary["naming"] == naming]
            .set_index("order_code")
            .loc[ORDER]
        )
        axes[0].plot(
            x,
            data["reward"],
            "o-",
            color=color,
            label=label,
            linewidth=1.8,
        )
        axes[1].plot(
            x,
            data["sustained_loop"],
            "o-",
            color=color,
            label=label,
            linewidth=1.8,
        )

    for axis in axes[:2]:
        axis.set_xticks(x, ORDER_LABELS)
        axis.set_xlabel("Node-row order / neighbor order")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean reward")
    axes[0].set_ylim(0.65, 1.0)
    axes[0].set_title("A  Planning performance", loc="left")
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("Sustained-recurrence probability")
    axes[1].set_ylim(0, 0.68)
    axes[1].set_title("B  Recurrent CoT states", loc="left")

    labels = [
        ("early_recurrence_fraction", "All exact returns"),
        ("early_immediate_repeat_fraction", "Immediate repeats"),
        ("early_delayed_return_fraction", "Delayed returns"),
        ("early_churn", "Candidate change"),
    ]
    selected = (
        fixed[fixed["prefix_tokens"] == 1024]
        .set_index("metric")
        .loc[[metric for metric, _ in labels]]
    )
    y = np.arange(len(labels))
    estimate = selected["names_minus_numeric"].to_numpy()
    axes[2].errorbar(
        estimate,
        y,
        xerr=np.vstack(
            [
                estimate - selected["bootstrap_ci_low"].to_numpy(),
                selected["bootstrap_ci_high"].to_numpy() - estimate,
            ]
        ),
        fmt="o",
        color="#6F4E7C",
        capsize=3,
    )
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_yticks(y, [label for _, label in labels])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Names − numeric (paired mean, 95% CI)")
    axes[2].set_title("C  First 1,024 reasoning tokens", loc="left")
    axes[2].spines[["top", "right", "left"]].set_visible(False)
    axes[2].tick_params(axis="y", length=0)

    fig.tight_layout()
    fig.savefig(
        RESULTS / "sequential_mechanism_candidate.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        RESULTS / "sequential_mechanism_candidate.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Wrote {RESULTS / 'sequential_mechanism_candidate.pdf'}")


if __name__ == "__main__":
    main()
