"""Test whether recurrence and production collapse generalize across models.

This analysis uses only already-stored CoT responses from the four-condition
node-order × neighbor-order manipulation. It makes no model calls.
"""

from __future__ import annotations

from itertools import groupby
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/thinkahead-matplotlib-cache")

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from analysis.mechanism_experiments.run import (
    label_to_coordinate,
    load_map_json,
)
from analysis.mechanism_experiments.temporal_loops import sustained_onset
from analysis.mechanism_experiments.trace_dynamics import all_candidate_paths


MODELS = (
    "gpt-4.1-2025-04-14",
    "gpt-4o-2024-08-06",
    "llama3",
    "llama4",
)
NAMINGS = ("random_naming", "names_naming")
ORDERS = {
    "sorted_nodes_sorted_edges": ("sorted", "sorted", "SS"),
    "sorted_nodes_optimal_ordered_edges": ("sorted", "aligned", "SO"),
    "optimal_ordered_nodes_sorted_edges": ("aligned", "sorted", "OS"),
    "optimal_ordered_nodes_optimal_ordered_edges": ("aligned", "aligned", "OO"),
}


def maximum_true_streak(values: list[float]) -> int:
    return max(
        [len(list(run)) for value, run in groupby(map(int, values)) if value]
        or [0]
    )


def trace_features(reasoning: object, labels: dict) -> dict[str, float]:
    if not isinstance(reasoning, str) or not reasoning:
        return {
            "candidate_coverage": 0.0,
            "candidate_count": 0.0,
            "recurrence_fraction": math.nan,
            "immediate_repeat_fraction": math.nan,
            "delayed_return_fraction": math.nan,
            "sustained_recurrence": 0.0,
            "maximum_immediate_streak": 0.0,
            "repeat_onset_probability": math.nan,
            "repeat_continuation_probability": math.nan,
            "reasoning_characters": 0.0,
        }
    candidates = [
        tuple(candidate)
        for candidate, _, _ in all_candidate_paths(reasoning, labels)
    ]
    if not candidates:
        return {
            "candidate_coverage": 0.0,
            "candidate_count": 0.0,
            "recurrence_fraction": math.nan,
            "immediate_repeat_fraction": math.nan,
            "delayed_return_fraction": math.nan,
            "sustained_recurrence": 0.0,
            "maximum_immediate_streak": 0.0,
            "repeat_onset_probability": math.nan,
            "repeat_continuation_probability": math.nan,
            "reasoning_characters": float(len(reasoning)),
        }
    seen: set[tuple] = set()
    repeated: list[float] = []
    immediate: list[float] = []
    delayed: list[float] = []
    for index, candidate in enumerate(candidates):
        is_repeat = candidate in seen
        is_immediate = index > 0 and candidate == candidates[index - 1]
        repeated.append(float(is_repeat))
        immediate.append(float(is_immediate))
        delayed.append(float(is_repeat and not is_immediate))
        seen.add(candidate)
    onset = [
        immediate[index]
        for index in range(1, len(immediate))
        if immediate[index - 1] == 0
    ]
    continuation = [
        immediate[index]
        for index in range(1, len(immediate))
        if immediate[index - 1] == 1
    ]
    events = [{"is_repeat": value} for value in repeated]
    return {
        "candidate_coverage": 1.0,
        "candidate_count": float(len(candidates)),
        "recurrence_fraction": float(np.mean(repeated)),
        "immediate_repeat_fraction": float(np.mean(immediate)),
        "delayed_return_fraction": float(np.mean(delayed)),
        "sustained_recurrence": float(sustained_onset(events) is not None),
        "maximum_immediate_streak": float(maximum_true_streak(immediate)),
        "repeat_onset_probability": (
            float(np.mean(onset)) if onset else math.nan
        ),
        "repeat_continuation_probability": (
            float(np.mean(continuation)) if continuation else math.nan
        ),
        "reasoning_characters": float(len(reasoning)),
    }


def load_runs() -> pd.DataFrame:
    rows: list[dict] = []
    map_cache: dict[tuple[str, str], dict] = {}
    for model in MODELS:
        for naming in NAMINGS:
            for order, (node_order, edge_order, code) in ORDERS.items():
                directory = (
                    ROOT
                    / "results"
                    / model
                    / "CoTStrategy"
                    / naming
                    / order
                    / "ids"
                    / "1"
                )
                raw_path = directory / "results.csv"
                analysis_path = directory / "path_analysis_results.csv"
                if not raw_path.exists() or not analysis_path.exists():
                    continue
                raw = pd.read_csv(raw_path).rename(columns={"trialID": "TrialID"})
                analysis = pd.read_csv(analysis_path)
                merged = raw.merge(
                    analysis[
                        [
                            "TrialID",
                            "percentage_total_rewards_collected_in_valid_segment",
                            "task_completed_successfully",
                        ]
                    ],
                    on="TrialID",
                    how="left",
                    validate="one_to_one",
                )
                model_config = (
                    str(raw["model_config"].iloc[0])
                    if "model_config" in raw and len(raw)
                    else ""
                )
                for _, run in merged.iterrows():
                    key = (str(run["TrialID"]), naming)
                    if key not in map_cache:
                        map_cache[key] = label_to_coordinate(
                            load_map_json(ROOT, *key)
                        )
                    labels = map_cache[key]
                    finish_reason = (
                        run.get("finish_reason")
                        if isinstance(run.get("finish_reason"), str)
                        else ""
                    )
                    no_path = not isinstance(run.get("path"), str)
                    rows.append(
                        {
                            "model": model,
                            "naming": naming,
                            "order": order,
                            "order_code": code,
                            "node_order": node_order,
                            "edge_order": edge_order,
                            "trial_id": run["TrialID"],
                            "reward": float(
                                run[
                                    "percentage_total_rewards_collected_in_valid_segment"
                                ]
                                or 0
                            )
                            / 100.0,
                            "success": float(
                                bool(run["task_completed_successfully"])
                            ),
                            "no_path": float(no_path),
                            "length_failure": float(finish_reason == "length"),
                            "finish_reason_recorded": float(bool(finish_reason)),
                            "model_config": model_config,
                            **trace_features(run.get("reasoning"), labels),
                        }
                    )
    return pd.DataFrame(rows)


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["model", "naming", "order_code"], as_index=False)
        .agg(
            n_recorded=("trial_id", "size"),
            n_graphs=("trial_id", "nunique"),
            no_path=("no_path", "mean"),
            length_failure=("length_failure", "mean"),
            reward=("reward", "mean"),
            success=("success", "mean"),
            candidate_coverage=("candidate_coverage", "mean"),
            candidate_count=("candidate_count", "mean"),
            recurrence_fraction=("recurrence_fraction", "mean"),
            immediate_repeat_fraction=("immediate_repeat_fraction", "mean"),
            delayed_return_fraction=("delayed_return_fraction", "mean"),
            sustained_recurrence=("sustained_recurrence", "mean"),
            maximum_immediate_streak=("maximum_immediate_streak", "mean"),
            reasoning_characters=("reasoning_characters", "mean"),
        )
        .sort_values(["model", "naming", "order_code"])
    )


def transition_model(frame: pd.DataFrame) -> pd.DataFrame:
    """Does a previous repeat predict another repeat, net of observed error?"""

    event_path = RESULTS / "cross_model_candidate_transitions.csv"
    event_rows: list[dict] = []
    # Re-extract transitions only for runs with candidates. This keeps the run
    # table compact while making the event-level model fully auditable.
    map_cache: dict[tuple[str, str], dict] = {}
    raw_index: dict[tuple[str, str, str, str], object] = {}
    for model in MODELS:
        for naming in NAMINGS:
            for order in ORDERS:
                path = (
                    ROOT
                    / "results"
                    / model
                    / "CoTStrategy"
                    / naming
                    / order
                    / "ids"
                    / "1"
                    / "results.csv"
                )
                if not path.exists():
                    continue
                raw = pd.read_csv(path)
                for _, row in raw.iterrows():
                    raw_index[(model, naming, order, str(row["trialID"]))] = row.get(
                        "reasoning"
                    )
    outcome_index = frame.set_index(
        ["model", "naming", "order", "trial_id"]
    )
    for key, reasoning in raw_index.items():
        model, naming, order, trial_id = key
        if not isinstance(reasoning, str):
            continue
        map_key = (trial_id, naming)
        if map_key not in map_cache:
            map_cache[map_key] = label_to_coordinate(
                load_map_json(ROOT, *map_key)
            )
        candidates = [
            tuple(candidate)
            for candidate, _, _ in all_candidate_paths(
                reasoning, map_cache[map_key]
            )
        ]
        if len(candidates) < 3:
            continue
        immediate = [
            float(index > 0 and candidate == candidates[index - 1])
            for index, candidate in enumerate(candidates)
        ]
        outcome = outcome_index.loc[key]
        for index in range(2, len(candidates)):
            event_rows.append(
                {
                    "model": model,
                    "naming": naming,
                    "order": order,
                    "trial_id": trial_id,
                    "position": index / max(1, len(candidates) - 1),
                    "reward": outcome["reward"],
                    "immediate_repeat": immediate[index],
                    "previous_immediate_repeat": immediate[index - 1],
                }
            )
    events = pd.DataFrame(event_rows)
    events.to_csv(event_path, index=False)
    events["names"] = (events["naming"] == "names_naming").astype(int)
    fitted = smf.glm(
        "immediate_repeat ~ names * previous_immediate_repeat + "
        "position + reward + I(reward ** 2) + C(model) + C(order)",
        data=events,
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": events["trial_id"]})
    terms = ["names", "previous_immediate_repeat", "names:previous_immediate_repeat"]
    return pd.DataFrame(
        {
            "term": terms,
            "log_odds": fitted.params[terms].to_numpy(),
            "odds_ratio": np.exp(fitted.params[terms].to_numpy()),
            "ci_low": np.exp(fitted.conf_int().loc[terms, 0].to_numpy()),
            "ci_high": np.exp(fitted.conf_int().loc[terms, 1].to_numpy()),
            "cluster_robust_p": fitted.pvalues[terms].to_numpy(),
            "n_events": len(events),
            "n_graphs": events["trial_id"].nunique(),
        }
    )


def make_figure(summary: pd.DataFrame, transitions: pd.DataFrame) -> None:
    models = list(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.8))
    ss = summary[summary["order_code"] == "SS"]
    x = np.arange(len(models))
    width = 0.35
    for offset, naming, color, label in (
        (-width / 2, "random_naming", "#4C78A8", "Numeric"),
        (width / 2, "names_naming", "#F58518", "Names"),
    ):
        values = (
            ss[ss["naming"] == naming]
            .set_index("model")
            .reindex(models)["immediate_repeat_fraction"]
        )
        axes[0].bar(x + offset, values, width, color=color, label=label)
    axes[0].set_xticks(x, ["GPT-4.1", "GPT-4o", "Llama 3", "Llama 4"])
    axes[0].set_ylabel("Immediate candidate-repeat fraction")
    axes[0].set_title("A  Sorted rows and neighbors", loc="left")
    axes[0].legend(frameon=False)

    display = transitions.set_index("term").loc[
        ["names", "previous_immediate_repeat", "names:previous_immediate_repeat"]
    ]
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
    axes[1].set_title("B  Error-matched transition model", loc="left")
    axes[1].spines[["top", "right", "left"]].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(RESULTS / "cross_model_sequential.pdf", bbox_inches="tight")
    fig.savefig(
        RESULTS / "cross_model_sequential.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    transitions: pd.DataFrame,
) -> None:
    transition = transitions.set_index("term")
    lines = [
        "# Cross-model sequential recurrence and production collapse",
        "",
        "This analysis reuses stored CoT responses only; it makes no model calls.",
        "Candidate extraction is identical across models and maps every label",
        "system back to graph coordinates.",
        "",
        "## Extraction and outcome audit",
        "",
    ]
    for model in MODELS:
        subset = frame[frame["model"] == model]
        lines.append(
            f"- {model}: {len(subset):,} recorded runs, "
            f"{int(subset['no_path'].sum())} explicit no-path rows, "
            f"candidate coverage {subset['candidate_coverage'].mean():.3f}."
        )
    lines.extend(
        [
            "",
            "Some older baseline files have fewer than 90 recorded rows and do",
            "not store finish reasons. Explicit length-failure rates must therefore",
            "not be interpreted as complete cross-model incidence estimates.",
            "",
            "Arrow-delimited candidate coverage is only about 9% for GPT-4o and",
            "Llama 3, versus 94% for GPT-4.1, because the models use different",
            "reasoning formats. Cross-model candidate-recurrence means are therefore",
            "not comparable; the transition model below is dominated by GPT-4.1 and",
            "is retained only as an extraction-sensitivity analysis.",
            "",
            "## Sequential transition test",
            "",
        ]
    )
    for term in transition.index:
        row = transition.loc[term]
        lines.append(
            f"- {term}: odds ratio {row['odds_ratio']:.3f}, 95% CI "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}], "
            f"cluster-robust p={row['cluster_robust_p']:.3g}."
        )
    lines.extend(
        [
            "",
            "The model controls for final reward (linear and quadratic terms),",
            "relative trace position, model, and serialization condition, with",
            "standard errors clustered by graph. The previous-repeat term tests",
            "generic sequential persistence. The interaction tests whether names",
            "change the strength of that persistence rather than merely increasing",
            "entry into a repeat state.",
            "",
            "## Condition table",
            "",
            "See `cross_model_condition_summary.csv`. Comparisons involving",
            "length failures should prioritize the three non-baseline order cells,",
            "where GPT-4o and Llama 3 used equal 15,000-token budgets in both",
            "label conditions.",
        ]
    )
    (RESULTS / "cross_model_sequential_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    frame = load_runs()
    summary = condition_summary(frame)
    transitions = transition_model(frame)
    frame.to_csv(RESULTS / "cross_model_sequential_runs.csv", index=False)
    summary.to_csv(RESULTS / "cross_model_condition_summary.csv", index=False)
    transitions.to_csv(RESULTS / "cross_model_transition_model.csv", index=False)
    make_figure(summary, transitions)
    write_report(frame, summary, transitions)
    print(f"Wrote cross-model sequential analysis to {RESULTS}")


if __name__ == "__main__":
    main()
