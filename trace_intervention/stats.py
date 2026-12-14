"""Paired contrasts for the trace-intervention design.

Three summaries, all paired, all on the same unit of resampling:

``within_representation``
    Y(branch) - Y(control) within one stored prefix, averaged over replicates.
    Resampled over sources. Because selection takes at most one prompt per
    graph, a source is a graph, so there is no residual clustering to model.

``representation_gap``
    Names minus Numeric at the *level* of each branch, paired by graph and
    prompt. On the ``none`` branch this is the paradigm check: does plain
    continuation from a 1,024-token prefix still reproduce the reward gap the
    paper is trying to explain?

``interaction``
    (branch - control)_Names - (branch - control)_Numeric. This is the test of
    whether dependence on the generated context is itself
    representation-conditional.

Inference is a paired sign-flip permutation test plus a bootstrap interval,
Holm-corrected across the branch contrasts within each (summary, outcome)
family. Families are fixed in ``config.py`` before any response is scored.
Describe them as a priori contrasts of primary interest, never as
pre-registered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.mechanism_experiments.run import (
    bootstrap_mean_ci,
    holm_adjust,
    stable_seed,
)

from analysis.trace_intervention.config import (
    ALL_OUTCOMES,
    BOOTSTRAP_ITERATIONS,
    BRANCH_CONTROL,
    BRANCHES,
    CONFIRMATORY_SUMMARY_TYPES,
    OUTCOME_FAMILY,
    PERMUTATION_ITERATIONS,
    PREFIX_TOKEN_BUDGET,
    SEED,
)


def sign_flip_p(values: np.ndarray, iterations: int, seed: int) -> float:
    """Two-sided paired permutation test on within-source differences."""

    data = values[np.isfinite(values)]
    if data.size == 0:
        return float("nan")
    if np.allclose(data, 0.0):
        return 1.0
    observed = abs(data.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(iterations, data.size))
    null = np.abs((signs * data).mean(axis=1))
    return float((1 + int((null >= observed).sum())) / (1 + iterations))


# Two-sided alpha .05 at 80% power, normal approximation: z_.975 + z_.80.
POWER_CONSTANT = 2.802


def describe(values: pd.Series, seed: int) -> dict:
    data = values.dropna().to_numpy(dtype=float)
    if data.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "sd": float("nan"),
            "dz": float("nan"),
            "mde80": float("nan"),
            "p_value": float("nan"),
        }
    low, high = bootstrap_mean_ci(
        pd.Series(data), iterations=BOOTSTRAP_ITERATIONS, seed=seed
    )
    spread = data.std(ddof=1) if data.size > 1 else 0.0
    # The smallest effect this contrast could have detected. Reported on every
    # row so a null is never quoted without its own power statement attached.
    mde = (
        POWER_CONSTANT * spread / np.sqrt(data.size)
        if spread > 0 and data.size > 1
        else float("nan")
    )
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "ci95_low": low,
        "ci95_high": high,
        "sd": float(spread),
        "dz": float(data.mean() / spread) if spread > 0 else float("nan"),
        "mde80": float(mde),
        "p_value": sign_flip_p(data, PERMUTATION_ITERATIONS, seed),
    }


def cell_means(scored: pd.DataFrame) -> pd.DataFrame:
    """One value per (source, branch, outcome), averaged over replicates."""

    usable = scored[scored.status == "ok"] if "status" in scored else scored
    outcomes = [name for name in ALL_OUTCOMES if name in usable.columns]
    grouped = (
        usable.groupby(
            [
                "pair_id",
                "source_id",
                "trial_id",
                "task_id",
                "condition",
                "selection_cell",
                "serialization",
                "branch",
            ],
            dropna=False,
        )[outcomes]
        .mean()
        .reset_index()
    )
    return grouped.melt(
        id_vars=[
            "pair_id",
            "source_id",
            "trial_id",
            "task_id",
            "condition",
            "selection_cell",
            "serialization",
            "branch",
        ],
        value_vars=outcomes,
        var_name="outcome",
        value_name="value",
    )


def paired_differences(means: pd.DataFrame) -> pd.DataFrame:
    """Branch minus control, within the same stored prefix."""

    control = means[means.branch == BRANCH_CONTROL].rename(
        columns={"value": "control_value"}
    )[["source_id", "outcome", "control_value"]]
    treated = means[means.branch != BRANCH_CONTROL]
    merged = treated.merge(control, on=["source_id", "outcome"], how="inner")
    merged["difference"] = merged["value"] - merged["control_value"]
    return merged


def _summarise(
    frame: pd.DataFrame, value_column: str, group_columns: list[str], summary_type: str
) -> pd.DataFrame:
    rows: list[dict] = []
    for keys, group in frame.groupby(group_columns, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        record = dict(zip(group_columns, keys))
        seed = stable_seed(SEED, summary_type, *keys)
        record.update(describe(group[value_column], seed))
        record["summary_type"] = summary_type
        record["family"] = OUTCOME_FAMILY.get(record["outcome"], "exploratory")
        record["role"] = (
            "confirmatory"
            if summary_type in CONFIRMATORY_SUMMARY_TYPES
            else "descriptive"
        )
        rows.append(record)
    return pd.DataFrame(rows)


def label_power(summary: pd.DataFrame) -> pd.DataFrame:
    """Say in words what each row can and cannot support.

    A non-significant result whose observed effect is smaller than the effect
    the contrast could have detected is uninformative, not evidence of no
    effect. Labelling it here keeps that distinction out of the prose, where it
    is easy to lose.
    """

    if summary.empty:
        return summary
    summary = summary.copy()
    significant = summary.p_holm.notna() & (summary.p_holm < 0.05)
    detectable = summary.mde80.notna() & (summary["mean"].abs() >= summary.mde80)
    summary["interpretation"] = np.where(
        significant,
        "supported",
        np.where(detectable, "null (adequately powered)", "inconclusive (underpowered)"),
    )
    return summary


def add_holm(summary: pd.DataFrame) -> pd.DataFrame:
    """Holm within each (summary_type, outcome) family, across branch contrasts."""

    if summary.empty:
        return summary
    summary = summary.copy()
    summary["p_holm"] = np.nan
    group_columns = ["summary_type", "outcome"]
    if "condition" in summary.columns:
        group_columns.append("condition")
    for _, index in summary.groupby(group_columns, dropna=False).groups.items():
        block = summary.loc[index]
        finite = block.p_value.notna().to_numpy()
        if not finite.any():
            continue
        summary.loc[block.index[finite], "p_holm"] = holm_adjust(
            block.p_value.to_numpy()[finite]
        )
    summary["family_size"] = summary.groupby(group_columns, dropna=False)[
        "p_value"
    ].transform("count")
    return summary


def within_representation(differences: pd.DataFrame) -> pd.DataFrame:
    return _summarise(
        differences,
        "difference",
        ["condition", "branch", "outcome"],
        "within_representation",
    )


def representation_gap(means: pd.DataFrame) -> pd.DataFrame:
    """Names minus Numeric at each branch level, paired by graph and prompt."""

    wide = means.pivot_table(
        index=["pair_id", "branch", "outcome"],
        columns="condition",
        values="value",
        aggfunc="first",
    ).reset_index()
    if not {"Names", "Numeric"}.issubset(wide.columns):
        return pd.DataFrame()
    wide["difference"] = wide["Names"] - wide["Numeric"]
    return _summarise(
        wide, "difference", ["branch", "outcome"], "representation_gap"
    )


def interaction(differences: pd.DataFrame) -> pd.DataFrame:
    wide = differences.pivot_table(
        index=["pair_id", "branch", "outcome"],
        columns="condition",
        values="difference",
        aggfunc="first",
    ).reset_index()
    if not {"Names", "Numeric"}.issubset(wide.columns):
        return pd.DataFrame()
    wide["difference"] = wide["Names"] - wide["Numeric"]
    return _summarise(wide, "difference", ["branch", "outcome"], "interaction")


def design_check(scored: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Assumption checks that belong in the supplement, not in a footnote."""

    rows: list[dict] = []
    ok = scored[scored.status == "ok"] if "status" in scored else scored

    rows.append(
        {
            "check": "calls_completed",
            "value": float(len(ok)),
            "reference": float(len(manifest)),
            "detail": "successful responses out of planned calls",
        }
    )
    complete = (
        ok.groupby("source_id")["branch"].nunique().eq(len(BRANCHES)).sum()
        if not ok.empty
        else 0
    )
    rows.append(
        {
            "check": "sources_with_all_branches",
            "value": float(complete),
            "reference": float(ok.source_id.nunique() if not ok.empty else 0),
            "detail": "a partial source drops out of every paired contrast",
        }
    )

    inserted = manifest[manifest.branch != "none"]
    spread = (
        inserted.groupby("source_id")["intervention_tokens"].agg(lambda s: s.max() - s.min())
        if not inserted.empty
        else pd.Series(dtype=float)
    )
    rows.append(
        {
            "check": "max_intervention_token_spread",
            "value": float(spread.max()) if len(spread) else float("nan"),
            "reference": 0.0,
            "detail": "largest within-source length mismatch across inserted branches",
        }
    )
    rows.append(
        {
            "check": "prefix_tokens_mean",
            "value": float(manifest.prefix_tokens.mean()),
            "reference": float(PREFIX_TOKEN_BUDGET),
            "detail": "mean stored-trace prefix length actually used",
        }
    )
    if "serialization" in manifest.columns:
        counts = manifest.drop_duplicates("pair_id").serialization.value_counts()
        rows.append(
            {
                "check": "serialization_balance_adjacency",
                "value": float(counts.get("adjacency", 0)),
                "reference": float(counts.get("incident", 0)),
                "detail": "adjacency versus incident graph rendering across pairs",
            }
        )
    if "replicate" in ok.columns and ok.replicate.nunique() > 1:
        spread = (
            ok.groupby(["source_id", "branch"])["reward"].agg(
                lambda s: s.max() - s.min()
            )
        )
        rows.append(
            {
                "check": "mean_replicate_reward_spread",
                "value": float(spread.mean()),
                "reference": 0.0,
                "detail": "within-cell sampling noise on the primary outcome",
            }
        )
    return pd.DataFrame(rows)


def run_all(scored: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    means = cell_means(scored)
    differences = paired_differences(means)
    summary = pd.concat(
        [
            add_holm(within_representation(differences)),
            add_holm(representation_gap(means)),
            add_holm(interaction(differences)),
        ],
        ignore_index=True,
    )
    summary = label_power(summary)
    ordered = [
        "summary_type",
        "role",
        "family",
        "outcome",
        "condition",
        "branch",
        "n",
        "mean",
        "ci95_low",
        "ci95_high",
        "sd",
        "dz",
        "mde80",
        "p_value",
        "p_holm",
        "family_size",
        "interpretation",
    ]
    summary = summary.reindex(columns=[c for c in ordered if c in summary.columns])
    branch_order = {name: index for index, name in enumerate(BRANCHES)}
    summary = summary.sort_values(
        ["summary_type", "family", "outcome", "branch"],
        key=lambda column: column.map(branch_order)
        if column.name == "branch"
        else column,
    ).reset_index(drop=True)
    return {
        "cell_means": means,
        "paired_differences": differences,
        "summary": summary,
        "design_check": design_check(scored, manifest),
    }
