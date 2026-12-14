"""Adapt the slide deck's matched-error idea to candidate-path recurrence.

The key tests are:

1. At the same observed reward/error, do names traces still repeat more?
2. Does one immediate repeat predict another (sequential persistence)?
3. Does names relabeling change persistence itself, or primarily entry into a
   generic recurrent state?

No model calls are made.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUN_KEYS = ["trial_id", "task_id", "naming"]
TERMS = [
    "names",
    "previous_immediate_repeat",
    "names:previous_immediate_repeat",
]


def prepare_events() -> pd.DataFrame:
    events = pd.read_csv(RESULTS / "temporal_candidate_events.csv").sort_values(
        RUN_KEYS + ["candidate_index"]
    )
    events["previous_immediate_repeat"] = events.groupby(
        RUN_KEYS
    )["is_immediate_repeat"].shift(1)
    events = events.dropna(subset=["previous_immediate_repeat"]).copy()
    events["names"] = (events["naming"] == "names_naming").astype(int)
    events["reward_band"] = pd.cut(
        events["reward"],
        [-0.01, 0.499, 0.749, 0.999, 1.01],
        labels=["<.50", ".50–.74", ".75–.99", "1.00"],
    )
    return events


def fit_transition_model(events: pd.DataFrame) -> pd.DataFrame:
    fitted = smf.gee(
        "is_immediate_repeat ~ names * previous_immediate_repeat + "
        "position + reward + I(reward ** 2) + C(task_id)",
        groups="trial_id",
        data=events,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Independence(),
    ).fit()
    confidence = fitted.conf_int().loc[TERMS]
    return pd.DataFrame(
        {
            "term": TERMS,
            "log_odds": fitted.params[TERMS].to_numpy(),
            "odds_ratio": np.exp(fitted.params[TERMS].to_numpy()),
            "ci_low": np.exp(confidence[0].to_numpy()),
            "ci_high": np.exp(confidence[1].to_numpy()),
            "robust_p": fitted.pvalues[TERMS].to_numpy(),
            "n_events": len(events),
            "n_graphs": events["trial_id"].nunique(),
        }
    )


def error_matched_table(events: pd.DataFrame) -> pd.DataFrame:
    return (
        events.groupby(["reward_band", "naming"], observed=True, as_index=False)
        .agg(
            n_events=("is_immediate_repeat", "size"),
            n_graphs=("trial_id", "nunique"),
            immediate_repeat_fraction=("is_immediate_repeat", "mean"),
            repeat_continuation_probability=(
                "is_immediate_repeat",
                lambda values: float(
                    values[
                        events.loc[values.index, "previous_immediate_repeat"] == 1
                    ].mean()
                )
                if (
                    events.loc[values.index, "previous_immediate_repeat"] == 1
                ).any()
                else np.nan,
            ),
        )
    )


def representation_by_error_model(events: pd.DataFrame) -> pd.DataFrame:
    fitted = smf.gee(
        "is_immediate_repeat ~ names * reward + "
        "previous_immediate_repeat + position + C(task_id)",
        groups="trial_id",
        data=events,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Independence(),
    ).fit()
    terms = ["names", "reward", "names:reward", "previous_immediate_repeat"]
    confidence = fitted.conf_int().loc[terms]
    return pd.DataFrame(
        {
            "term": terms,
            "log_odds": fitted.params[terms].to_numpy(),
            "odds_ratio": np.exp(fitted.params[terms].to_numpy()),
            "ci_low": np.exp(confidence[0].to_numpy()),
            "ci_high": np.exp(confidence[1].to_numpy()),
            "robust_p": fitted.pvalues[terms].to_numpy(),
        }
    )


def make_figure(
    matched: pd.DataFrame,
    transitions: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.65))
    bands = ["<.50", ".50–.74", ".75–.99", "1.00"]
    x = np.arange(4)
    for naming, color, label in (
        ("random_naming", "#4C78A8", "Numeric"),
        ("names_naming", "#F58518", "Names"),
    ):
        values = (
            matched[matched["naming"] == naming]
            .set_index("reward_band")
            .loc[bands, "immediate_repeat_fraction"]
        )
        axes[0].plot(x, values, "o-", color=color, label=label)
    axes[0].set_xticks(x, bands)
    axes[0].set_xlabel("Final reward collected")
    axes[0].set_ylabel("Immediate candidate-repeat fraction")
    axes[0].set_title("A  Recurrence at matched error", loc="left")
    axes[0].legend(frameon=False)

    display = transitions.set_index("term").loc[TERMS]
    y = np.arange(3)
    axes[1].errorbar(
        display["odds_ratio"],
        y,
        xerr=np.vstack(
            [
                display["odds_ratio"] - display["ci_low"],
                display["ci_high"] - display["odds_ratio"],
            ]
        ),
        fmt="o",
        capsize=3,
        color="#6F4E7C",
    )
    axes[1].axvline(1, color="black", linewidth=0.8)
    axes[1].set_yticks(
        y,
        ["Names", "Previous repeat", "Names × previous repeat"],
    )
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Odds ratio for next immediate repeat (95% CI)")
    axes[1].set_title("B  Sequential persistence", loc="left")
    axes[1].spines[["top", "right", "left"]].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "sequential_transition.pdf", bbox_inches="tight")
    fig.savefig(
        RESULTS / "sequential_transition.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(
    events: pd.DataFrame,
    transitions: pd.DataFrame,
    error_model: pd.DataFrame,
    matched: pd.DataFrame,
) -> None:
    transition = transitions.set_index("term")
    interaction = error_model.set_index("term").loc["names:reward"]
    lines = [
        "# Error-matched sequential transition analysis",
        "",
        "This directly adapts the slide deck's error-versus-resurrection logic.",
        "Here, an immediate exact candidate repetition is the observable",
        "resurrection/stickiness event.",
        "",
        "## Transition model",
        "",
    ]
    for term in TERMS:
        row = transition.loc[term]
        lines.append(
            f"- {term}: OR={row['odds_ratio']:.3f}, 95% CI "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}], "
            f"robust p={row['robust_p']:.3g}."
        )
    lines.extend(
        [
            "",
            f"The analysis contains {len(events):,} candidate transitions from",
            f"{events['trial_id'].nunique()} graphs. It controls for relative",
            "trace position, final reward (linear and quadratic), and task wording;",
            "inference is graph-clustered through a binomial GEE.",
            "",
            "The names coefficient tests recurrence after matching observed error.",
            "The previous-repeat coefficient tests generic sequential persistence.",
            "The interaction tests whether names alter the amplification strength.",
            "",
            "## Error dependence",
            "",
            f"The names × reward interaction is OR={interaction['odds_ratio']:.3f}, "
            f"95% CI [{interaction['ci_low']:.3f}, "
            f"{interaction['ci_high']:.3f}], p={interaction['robust_p']:.3g}.",
            "Thus the extra names recurrence is not detectably confined to low-reward",
            "runs. See `sequential_error_matched_recurrence.csv` for the four",
            "descriptive reward bands.",
            "",
            "## Interpretation",
            "",
            "One immediate repetition substantially raises the odds of another:",
            "the autoregressive trace has a generic self-persistence dynamic.",
            "Names raise the probability of entering/re-entering an immediate-repeat",
            "state even at matched final error, but do not reliably change the",
            "strength of persistence once there. The most economical account is",
            "therefore representation-dependent entry into a generic sequential",
            "attractor, not a different search algorithm under names.",
            "",
            "This is a transition association, not a causal intervention on prior",
            "text. It is stronger than a full-trace correlation because it states",
            "a local temporal prediction, but latent difficulty can affect adjacent",
            "events.",
        ]
    )
    (RESULTS / "sequential_transition_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    events = prepare_events()
    transitions = fit_transition_model(events)
    error_model = representation_by_error_model(events)
    matched = error_matched_table(events)
    transitions.to_csv(RESULTS / "sequential_transition_model.csv", index=False)
    error_model.to_csv(
        RESULTS / "sequential_representation_by_error_model.csv",
        index=False,
    )
    matched.to_csv(
        RESULTS / "sequential_error_matched_recurrence.csv",
        index=False,
    )
    make_figure(matched, transitions)
    write_report(events, transitions, error_model, matched)
    print(f"Wrote sequential-transition analysis to {RESULTS}")


if __name__ == "__main__":
    main()
