"""Connect existing serialization-order interventions to CoT recurrence.

No model calls are made. This uses the same eight task-1 cells audited by
``order_controls.py`` and tests whether solution-aligned row/neighbor order
changes the probability of recurrent candidate-path states.
"""

from __future__ import annotations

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
from scipy.stats import spearmanr

from analysis.mechanism_experiments.order_controls import (
    NAMINGS,
    ORDERS,
    paired_test,
)
from analysis.mechanism_experiments.run import (
    coordinate_edges,
    holm_adjust,
    label_to_coordinate,
    load_map_json,
    parse_emitted_path,
)
from analysis.mechanism_experiments.temporal_loops import (
    candidate_events,
    summarize_events,
)


PRIMARY_METRIC = "sustained_loop"
SECONDARY_METRICS = [
    "candidate_coverage",
    "any_recurrence",
    "recurrence_first_half",
    "first_repeat_or_end",
]


def load_order_traces() -> pd.DataFrame:
    base = ROOT / "results" / "gpt-4.1-2025-04-14" / "CoTStrategy"
    rows: list[dict] = []
    map_cache: dict[tuple[str, str], tuple[dict, set]] = {}
    for naming in NAMINGS:
        for order, (node_order, edge_order, code) in ORDERS.items():
            raw = pd.read_csv(base / naming / order / "ids" / "1" / "results.csv")
            for _, run in raw.iterrows():
                reasoning = run["reasoning"] if isinstance(run["reasoning"], str) else ""
                path = run["path"] if isinstance(run["path"], str) else ""
                key = (str(run["trialID"]), naming)
                if key not in map_cache:
                    map_json = load_map_json(ROOT, *key)
                    labels = label_to_coordinate(map_json)
                    map_cache[key] = (
                        labels,
                        coordinate_edges(map_json, labels),
                    )
                labels, edges = map_cache[key]
                emitted = parse_emitted_path(path, labels)
                events = (
                    candidate_events(reasoning, emitted, labels, edges)
                    if reasoning and path
                    else []
                )
                summary = summarize_events(events)
                # No explicit candidate means no observed recurrence. Including
                # these traces avoids conditioning on an order-dependent
                # extraction event.
                rows.append(
                    {
                        "trial_id": run["trialID"],
                        "naming": naming,
                        "order": order,
                        "node_order": node_order,
                        "edge_order": edge_order,
                        "order_code": code,
                        "candidate_coverage": float(bool(events)),
                        "any_recurrence": (
                            summary["any_recurrence"] if events else 0.0
                        ),
                        "sustained_loop": (
                            summary["sustained_loop"] if events else 0.0
                        ),
                        "recurrence_first_half": (
                            summary["recurrence_first_half"] if events else 0.0
                        ),
                        "first_repeat_or_end": (
                            summary["first_repeat_or_end"] if events else 1.0
                        ),
                        "candidate_count": float(len(events)),
                    }
                )
    traces = pd.DataFrame(rows)
    outcomes = pd.read_csv(RESULTS / "order_control_runs.csv")
    return traces.merge(
        outcomes[
            ["trial_id", "naming", "order", "reward", "success"]
        ],
        on=["trial_id", "naming", "order"],
        how="left",
        validate="one_to_one",
    )


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(
            ["naming", "node_order", "edge_order", "order_code"],
            as_index=False,
        )
        .agg(
            n_runs=("trial_id", "size"),
            reward=("reward", "mean"),
            success=("success", "mean"),
            candidate_coverage=("candidate_coverage", "mean"),
            any_recurrence=("any_recurrence", "mean"),
            sustained_loop=("sustained_loop", "mean"),
            recurrence_first_half=("recurrence_first_half", "mean"),
            candidate_count=("candidate_count", "mean"),
        )
        .sort_values(["naming", "order_code"])
    )


def representation_loop_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for order, (_, _, code) in ORDERS.items():
        wide = frame[frame["order"] == order].pivot(
            index="trial_id", columns="naming", values=PRIMARY_METRIC
        )
        difference = wide["names_naming"] - wide["random_naming"]
        rows.append(
            {
                "order_code": code,
                "contrast": f"names_minus_numeric_{code}",
                **paired_test(difference, f"loop_gap_{code}"),
            }
        )
    result = pd.DataFrame(rows)
    result["holm_p_four_order_gaps"] = holm_adjust(result["wilcoxon_p"])
    return result


def factorial_contrasts(
    frame: pd.DataFrame,
    metric: str,
    *,
    family_column: str,
) -> pd.DataFrame:
    wide = frame.pivot(
        index="trial_id",
        columns=["naming", "node_order", "edge_order"],
        values=metric,
    ).dropna()
    rows: list[dict] = []
    for naming in NAMINGS:
        node_effect = (
            (
                wide[(naming, "optimal", "sorted")]
                - wide[(naming, "sorted", "sorted")]
            )
            + (
                wide[(naming, "optimal", "optimal")]
                - wide[(naming, "sorted", "optimal")]
            )
        ) / 2
        edge_effect = (
            (
                wide[(naming, "sorted", "optimal")]
                - wide[(naming, "sorted", "sorted")]
            )
            + (
                wide[(naming, "optimal", "optimal")]
                - wide[(naming, "optimal", "sorted")]
            )
        ) / 2
        for name, values in (
            ("aligned_node_main_effect", node_effect),
            ("aligned_edge_main_effect", edge_effect),
        ):
            rows.append(
                {
                    "naming": naming,
                    "contrast": name,
                    **paired_test(values, f"{metric}_{naming}_{name}"),
                }
            )
    ss_gap = (
        wide[("names_naming", "sorted", "sorted")]
        - wide[("random_naming", "sorted", "sorted")]
    )
    oo_gap = (
        wide[("names_naming", "optimal", "optimal")]
        - wide[("random_naming", "optimal", "optimal")]
    )
    rows.append(
        {
            "naming": "difference_in_differences",
            "contrast": "loop_gap_attenuation_SS_to_OO",
            **paired_test(
                oo_gap - ss_gap,
                f"{metric}_gap_attenuation",
            ),
        }
    )
    result = pd.DataFrame(rows)
    result[family_column] = holm_adjust(result["wilcoxon_p"])
    return result


def primary_factorial_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    return factorial_contrasts(
        frame,
        PRIMARY_METRIC,
        family_column="holm_p_primary_family",
    )


def order_change_coupling(frame: pd.DataFrame) -> pd.DataFrame:
    """Relate within-graph SS→OS changes in recurrence and reward."""

    rows: list[dict] = []
    for naming in NAMINGS:
        data = frame[frame["naming"] == naming]
        wide = data.pivot(
            index="trial_id",
            columns="order_code",
            values=["reward", "sustained_loop", "recurrence_first_half"],
        ).dropna()
        reward_change = wide[("reward", "OS")] - wide[("reward", "SS")]
        for metric in ("sustained_loop", "recurrence_first_half"):
            process_change = wide[(metric, "OS")] - wide[(metric, "SS")]
            test = spearmanr(process_change, reward_change)
            rows.append(
                {
                    "naming": naming,
                    "order_change": "SS_to_OS",
                    "process_metric": metric,
                    "n_graphs": len(wide),
                    "mean_reward_change": reward_change.mean(),
                    "mean_process_change": process_change.mean(),
                    "spearman_rho": test.statistic,
                    "spearman_p": test.pvalue,
                }
            )
    result = pd.DataFrame(rows)
    result["holm_p_coupling_family"] = holm_adjust(result["spearman_p"])
    return result


def make_figure(summary: pd.DataFrame) -> None:
    order = ["SS", "SO", "OS", "OO"]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.7))
    for naming, color, label in (
        ("random_naming", "#4C78A8", "Numeric"),
        ("names_naming", "#F58518", "Names"),
    ):
        data = summary[summary["naming"] == naming].set_index("order_code").loc[order]
        axes[0].plot(
            np.arange(4), data["reward"], "o-", color=color, label=label
        )
        axes[1].plot(
            np.arange(4), data["sustained_loop"], "o-", color=color, label=label
        )
    labels = ["Sorted /\nsorted", "Sorted /\naligned", "Aligned /\nsorted", "Aligned /\naligned"]
    axes[0].set_xticks(np.arange(4), labels)
    axes[1].set_xticks(np.arange(4), labels)
    axes[0].set_ylabel("Mean reward")
    axes[1].set_ylabel("Sustained-recurrence probability")
    axes[0].set_title("A  Planning performance", loc="left")
    axes[1].set_title("B  Recurrent CoT states", loc="left")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "order_trace_dynamics.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / "order_trace_dynamics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_report(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    gaps: pd.DataFrame,
    contrasts: pd.DataFrame,
    normalized_contrasts: pd.DataFrame,
    coupling: pd.DataFrame,
) -> None:
    table = summary.set_index(["naming", "order_code"])
    gap = gaps.set_index("order_code")
    contrast = contrasts.set_index(["naming", "contrast"])
    normalized = normalized_contrasts.set_index(["naming", "contrast"])

    def condition(naming: str, code: str) -> str:
        row = table.loc[(naming, code)]
        return (
            f"reward={row['reward']:.3f}, sustained recurrence="
            f"{row['sustained_loop']:.3f}, early-half recurrence="
            f"{row['recurrence_first_half']:.3f}, candidate events="
            f"{row['candidate_count']:.2f}"
        )

    def effect(naming: str, name: str) -> str:
        row = contrast.loc[(naming, name)]
        return (
            f"{row['estimate']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, "
            f"{row['bootstrap_ci_high']:+.3f}], Holm "
            f"p={row['holm_p_primary_family']:.3g}"
        )

    def normalized_effect(naming: str, name: str) -> str:
        row = normalized.loc[(naming, name)]
        return (
            f"{row['estimate']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, "
            f"{row['bootstrap_ci_high']:+.3f}], Holm "
            f"p={row['holm_p_normalized_family']:.3g}"
        )

    report = f"""# Serialization interventions and recurrent CoT states

## Design

This analysis reuses all {len(frame):,} existing task-1 CoT traces from the
representation × node-order × neighbor-order experiment. No model calls were
made. A sustained recurrent state is the same preregistered operationalization
used in `temporal_loop_report.md`: at least three returns to previously seen
candidate paths within five consecutive candidate events. Traces without an
explicit arrow-delimited candidate count as having no observed recurrence.

## Condition means

Numeric:

- SS: {condition('random_naming', 'SS')}
- SO: {condition('random_naming', 'SO')}
- OS: {condition('random_naming', 'OS')}
- OO: {condition('random_naming', 'OO')}

Names:

- SS: {condition('names_naming', 'SS')}
- SO: {condition('names_naming', 'SO')}
- OS: {condition('names_naming', 'OS')}
- OO: {condition('names_naming', 'OO')}

## Primary factorial test: sustained recurrence

- Aligned-node effect, numeric: {effect('random_naming', 'aligned_node_main_effect')}
- Aligned-node effect, names: {effect('names_naming', 'aligned_node_main_effect')}
- Aligned-neighbor effect, numeric: {effect('random_naming', 'aligned_edge_main_effect')}
- Aligned-neighbor effect, names: {effect('names_naming', 'aligned_edge_main_effect')}
- Attenuation of the names-minus-numeric loop gap from SS to OO:
  {effect('difference_in_differences', 'loop_gap_attenuation_SS_to_OO')}

Order-specific names-minus-numeric recurrence gaps:

"""
    for code in ("SS", "SO", "OS", "OO"):
        row = gap.loc[code]
        report += (
            f"- {code}: {row['estimate']:+.3f}, 95% CI "
            f"[{row['bootstrap_ci_low']:+.3f}, "
            f"{row['bootstrap_ci_high']:+.3f}], Holm "
            f"p={row['holm_p_four_order_gaps']:.3g}\n"
        )
    report += """

## Opportunity-normalized sensitivity

Aligned order also produces shorter traces with fewer candidate-path events,
which mechanically reduces opportunities to cross the sustained-recurrence
threshold. As a sensitivity analysis, recurrence in the first half is the
fraction of extracted candidate events that repeat an earlier candidate,
rather than a binary threshold:

"""
    report += (
        f"- Aligned-node effect, numeric: "
        f"{normalized_effect('random_naming', 'aligned_node_main_effect')}\n"
        f"- Aligned-node effect, names: "
        f"{normalized_effect('names_naming', 'aligned_node_main_effect')}\n"
        f"- Aligned-neighbor effect, numeric: "
        f"{normalized_effect('random_naming', 'aligned_edge_main_effect')}\n"
        f"- Aligned-neighbor effect, names: "
        f"{normalized_effect('names_naming', 'aligned_edge_main_effect')}\n"
        f"- Attenuation of the names-minus-numeric gap from SS to OO: "
        f"{normalized_effect('difference_in_differences', 'loop_gap_attenuation_SS_to_OO')}\n"
    )
    report += """

## Within-graph coupling

For the cleaner node-order contrast (SS→OS), the following exploratory
correlations relate each graph's recurrence change to its reward change:

"""
    for _, row in coupling.iterrows():
        report += (
            f"- {row['naming']} / {row['process_metric']}: mean reward change "
            f"{row['mean_reward_change']:+.3f}, mean process change "
            f"{row['mean_process_change']:+.3f}, rho={row['spearman_rho']:+.3f}, "
            f"Holm p={row['holm_p_coupling_family']:.3g}\n"
        )
    report += """

## Interpretation

The external serialization manipulation that improves planning also sharply
reduces recurrent candidate-path states, especially when node rows are aligned
with the solution. This supplies a controlled link from external sequence
order to internal visible-trace dynamics. The early-half normalized result
shows that the binary-loop finding is not explained only by fewer candidate
events. It does not prove that recurrence causes the reward improvement: an
easier, solution-aligned prompt can independently improve the answer and
shorten exploration. The within-graph change correlations are the more
demanding test of whether the two changes co-vary graph by graph.
"""
    (RESULTS / "order_trace_dynamics_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    frame = load_order_traces()
    summary = condition_summary(frame)
    gaps = representation_loop_gaps(frame)
    contrasts = primary_factorial_contrasts(frame)
    normalized_contrasts = factorial_contrasts(
        frame,
        "recurrence_first_half",
        family_column="holm_p_normalized_family",
    )
    coupling = order_change_coupling(frame)
    frame.to_csv(RESULTS / "order_trace_run_features.csv", index=False)
    summary.to_csv(RESULTS / "order_trace_condition_summary.csv", index=False)
    gaps.to_csv(RESULTS / "order_trace_representation_gaps.csv", index=False)
    contrasts.to_csv(RESULTS / "order_trace_factorial_contrasts.csv", index=False)
    normalized_contrasts.to_csv(
        RESULTS / "order_trace_normalized_contrasts.csv",
        index=False,
    )
    coupling.to_csv(RESULTS / "order_trace_change_coupling.csv", index=False)
    make_figure(summary)
    write_report(
        frame,
        summary,
        gaps,
        contrasts,
        normalized_contrasts,
        coupling,
    )
    print(f"Wrote serialization-to-trace analysis to {RESULTS}")


if __name__ == "__main__":
    main()
