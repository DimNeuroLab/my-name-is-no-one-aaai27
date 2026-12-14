from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm
import statsmodels.formula.api as smf

from analysis.semantic_ambiguity.cot_recurrence_mechanism import (
    _fit_binomial_glmm,
    _present_controls,
    _safe_exp,
    _tokenise,
)


BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:now|then|next|again|therefore|thus|so|however|let(?:'s| us)|we should|"
    r"i should|consider|checking|try|trying)\b[\s,:;\-–—]*",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class FirstRepetitionConfig:
    min_sentence_tokens: int = 8
    min_sentence_gap: int = 3
    semantic_enabled: bool = False
    semantic_threshold: float = 0.90
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    baseline_spline_df: int = 4
    early_fraction: float = 0.25


def _normalised_substantive_sentence(text: object) -> str:
    raw = " ".join(_tokenise(text))
    # Tokenisation has already removed punctuation. Strip a few discourse markers
    # only at the beginning so that repeated boilerplate does not create an event.
    previous = None
    while raw and raw != previous:
        previous = raw
        raw = BOILERPLATE_PREFIX_RE.sub("", raw).strip()
    return raw


def _semantic_scores(
    sentences: Sequence[str],
    *,
    min_gap: int,
    threshold: float,
    model,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(sentences)
    maxima = np.zeros(n, dtype=float)
    prior_indices = np.full(n, -1, dtype=int)
    events = np.zeros(n, dtype=bool)
    if model is None or n == 0:
        return maxima, prior_indices, events
    embeddings = model.encode(
        list(sentences),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    for i in range(n):
        limit = i - min_gap
        if limit < 0:
            continue
        similarities = embeddings[: limit + 1] @ embeddings[i]
        if similarities.size == 0:
            continue
        prior = int(np.argmax(similarities))
        score = float(similarities[prior])
        maxima[i] = score
        prior_indices[i] = prior
        events[i] = score >= threshold
    return maxima, prior_indices, events


def annotate_first_repetitions(
    steps: pd.DataFrame,
    config: FirstRepetitionConfig,
    *,
    semantic_model=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"trace_id", "sentence_index", "sentence_text", "sentence_tokens"}
    missing = sorted(required.difference(steps.columns))
    if missing:
        raise KeyError(f"Sentence-step file is missing required columns: {missing}")

    annotated_groups: list[pd.DataFrame] = []
    trace_rows: list[dict[str, object]] = []
    for trace_id, group in steps.groupby("trace_id", sort=False):
        group = group.sort_values("sentence_index").copy().reset_index(drop=True)
        group["substantive_normalised_sentence"] = group["sentence_text"].map(
            _normalised_substantive_sentence
        )
        group["first_exact_eligible"] = (
            pd.to_numeric(group["sentence_tokens"], errors="coerce")
            .fillna(0)
            .ge(config.min_sentence_tokens)
            & group["substantive_normalised_sentence"].ne("")
        )

        seen: dict[str, int] = {}
        exact_here = np.zeros(len(group), dtype=bool)
        exact_prior = np.full(len(group), -1, dtype=int)
        for row_i, row in group.iterrows():
            if not bool(row["first_exact_eligible"]):
                continue
            key = str(row["substantive_normalised_sentence"])
            sentence_index = int(row["sentence_index"])
            prior_index = seen.get(key)
            if prior_index is not None and sentence_index - prior_index >= config.min_sentence_gap:
                exact_here[row_i] = True
                exact_prior[row_i] = prior_index
            else:
                # Keep the earliest occurrence. This ensures the gap is measured
                # against the first substantive occurrence rather than a nearby echo.
                seen.setdefault(key, sentence_index)

        semantic_scores = np.zeros(len(group), dtype=float)
        semantic_prior = np.full(len(group), -1, dtype=int)
        semantic_here = np.zeros(len(group), dtype=bool)
        if config.semantic_enabled:
            eligible_positions = np.flatnonzero(group["first_exact_eligible"].to_numpy(dtype=bool))
            eligible_sentences = group.loc[eligible_positions, "sentence_text"].astype(str).tolist()
            scores, prior_positions, flags = _semantic_scores(
                eligible_sentences,
                min_gap=config.min_sentence_gap,
                threshold=config.semantic_threshold,
                model=semantic_model,
            )
            for local_i, row_i in enumerate(eligible_positions):
                semantic_scores[row_i] = scores[local_i]
                semantic_here[row_i] = flags[local_i]
                if prior_positions[local_i] >= 0:
                    semantic_prior[row_i] = int(
                        group.loc[eligible_positions[prior_positions[local_i]], "sentence_index"]
                    )

        transition_source = (
            group["repeated_transition_count_here"]
            if "repeated_transition_count_here" in group
            else pd.Series(0, index=group.index)
        )
        transition_here = (
            pd.to_numeric(transition_source, errors="coerce")
            .fillna(0)
            .gt(0)
            .to_numpy(dtype=bool)
        )

        group["first_exact_repetition_event_raw"] = exact_here
        group["first_exact_prior_sentence"] = np.where(exact_prior >= 0, exact_prior, np.nan)
        group["first_semantic_recurrence_score"] = semantic_scores
        group["first_semantic_repetition_event_raw"] = semantic_here
        group["first_semantic_prior_sentence"] = np.where(semantic_prior >= 0, semantic_prior, np.nan)
        group["first_transition_repetition_event_raw"] = transition_here

        event_specs: dict[str, np.ndarray] = {
            "exact": exact_here,
            "transition": transition_here,
        }
        if config.semantic_enabled:
            event_specs["semantic"] = semantic_here
            event_specs["combined"] = exact_here | semantic_here
        summary: dict[str, object] = {"trace_id": trace_id}
        total_eligible = int(group["first_exact_eligible"].astype(bool).sum())
        summary["first_repetition_sentence_steps"] = int(len(group))
        summary["first_repetition_eligible_sentences"] = total_eligible
        summary["first_repetition_valid_exact_risk"] = int(
            total_eligible >= config.min_sentence_gap + 1
        )
        summary["first_repetition_valid_transition_risk"] = int(len(group) >= 2)

        for label, flags in event_specs.items():
            positions = np.flatnonzero(flags)
            onset_row = int(positions[0]) if len(positions) else None
            onset_sentence = int(group.loc[onset_row, "sentence_index"]) if onset_row is not None else None
            if label in {"exact", "semantic", "combined"}:
                position_mask = group["first_exact_eligible"].to_numpy(dtype=bool)
                minimum_possible_position = int(config.min_sentence_gap)
            else:
                position_mask = np.ones(len(group), dtype=bool)
                minimum_possible_position = 0
            total_positions = int(position_mask.sum())
            if onset_row is not None:
                onset_position = int(position_mask[: onset_row + 1].sum() - 1)
                onset_fraction = onset_position / max(total_positions - 1, 1)
                risk_position = onset_position - minimum_possible_position
                risk_positions_total = max(total_positions - minimum_possible_position, 1)
                risk_fraction = (
                    risk_position / max(risk_positions_total - 1, 1)
                    if risk_position >= 0
                    else np.nan
                )
            else:
                onset_position = None
                onset_fraction = np.nan
                risk_fraction = np.nan
            group[f"first_{label}_repetition_event"] = False
            if onset_row is not None:
                group.loc[onset_row, f"first_{label}_repetition_event"] = True
            summary[f"first_{label}_repetition_any"] = int(onset_row is not None)
            summary[f"first_{label}_repetition_sentence"] = (
                onset_sentence if onset_sentence is not None else np.nan
            )
            summary[f"first_{label}_repetition_eligible_position"] = (
                onset_position if onset_position is not None else np.nan
            )
            summary[f"first_{label}_repetition_fraction"] = onset_fraction
            summary[f"first_{label}_repetition_risk_fraction"] = risk_fraction
            summary[f"first_{label}_repetition_early"] = int(
                onset_row is not None
                and np.isfinite(risk_fraction)
                and risk_fraction <= config.early_fraction
            )

        trace_rows.append(summary)
        annotated_groups.append(group)

    annotated = pd.concat(annotated_groups, ignore_index=True) if annotated_groups else pd.DataFrame()
    trace_summary = pd.DataFrame(trace_rows)
    return annotated, trace_summary


def build_risk_set(
    annotated_steps: pd.DataFrame,
    traces: pd.DataFrame,
    *,
    event_kind: str,
    min_risk_step: int = 0,
) -> pd.DataFrame:
    event_col = f"first_{event_kind}_repetition_event"
    if event_col not in annotated_steps:
        return pd.DataFrame()

    trace_columns = [
        column
        for column in (
            "trace_id",
            "paired_trace_key",
            "set",
            "is_people",
            "trace_z_task_context_spread",
            "trace_z_task_context_spread_x_people",
            "graph_key",
            "analysis_condition",
            "z_total_rewards",
            "z_grid_nodes",
            "trace_correct",
            "loop_detected",
        )
        if column in traces
    ]
    data = annotated_steps.merge(
        traces[trace_columns].drop_duplicates("trace_id"),
        on="trace_id",
        how="left",
        validate="many_to_one",
    )

    # Exact/semantic events are defined only on substantive eligible sentences.
    # Transition recurrence remains step-based because arrow transitions can be short.
    if event_kind in {"exact", "semantic", "combined"}:
        data = data[data["first_exact_eligible"].astype(bool)].copy()
    if data.empty:
        return data

    data = data.sort_values(["trace_id", "sentence_index"]).copy()
    data["risk_step_absolute"] = data.groupby("trace_id").cumcount()
    # Recurrence cannot occur until enough prior substantive steps exist. The
    # survival clock therefore starts at the first mathematically eligible step,
    # avoiding a deterministic all-zero pre-risk interval.
    data = data[data["risk_step_absolute"] >= int(min_risk_step)].copy()
    if data.empty:
        return data
    data["risk_step"] = data["risk_step_absolute"] - int(min_risk_step)
    first_event = (
        data.loc[data[event_col].astype(bool)]
        .groupby("trace_id")["risk_step"]
        .min()
    )
    data["first_event_risk_step"] = data["trace_id"].map(first_event)
    data = data[
        data["first_event_risk_step"].isna()
        | (data["risk_step"] <= data["first_event_risk_step"])
    ].copy()
    data["event"] = data[event_col].astype(int)
    data["log_risk_step"] = np.log1p(data["risk_step"].astype(float))
    maximum = data.groupby("trace_id")["risk_step"].transform("max").clip(lower=1)
    data["risk_fraction"] = data["risk_step"] / maximum
    return data


def _fit_hazard_model(
    risk: pd.DataFrame,
    *,
    model_id: str,
    subset: str,
    terms: Sequence[str],
    spline_df: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    work = risk if subset == "pooled" else risk[risk["set"].eq(subset)].copy()
    available = [term for term in terms if term in work.columns]
    required = ["event", "trace_id", "log_risk_step", *available]
    work = work.dropna(subset=list(dict.fromkeys(required))).copy()
    events = int(work["event"].sum()) if not work.empty else 0
    clusters = (
        work["paired_trace_key"].astype(str)
        if "paired_trace_key" in work and work["paired_trace_key"].notna().all()
        else work["trace_id"].astype(str)
    )
    baseline = f"bs(log_risk_step, df={int(spline_df)}, degree=3, include_intercept=False)"
    formula = "event ~ " + " + ".join([baseline, *available])
    summary: dict[str, object] = {
        "model_id": model_id,
        "subset": subset,
        "formula": formula,
        "n_risk_rows": int(len(work)),
        "traces": int(work["trace_id"].nunique()) if not work.empty else 0,
        "clusters": int(clusters.nunique()) if not work.empty else 0,
        "events": events,
    }
    if len(work) < 100 or events < 10 or work["event"].nunique() < 2:
        summary["status"] = "insufficient_events"
        return summary, []
    try:
        result = smf.gee(
            formula,
            groups=clusters,
            data=work,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Independence(),
        ).fit(maxiter=200)
    except Exception as exc:
        summary["status"] = f"fit_error:{type(exc).__name__}"
        summary["error"] = str(exc)
        return summary, []

    unstable = bool(
        np.any(~np.isfinite(result.bse.to_numpy(dtype=float)))
        or np.any(np.abs(result.params.to_numpy(dtype=float)) > 20)
    )
    summary["status"] = "unstable" if unstable else "ok"
    rows: list[dict[str, object]] = []
    for term, estimate, sd, pvalue in zip(
        result.params.index, result.params, result.bse, result.pvalues
    ):
        estimate = float(estimate)
        sd = float(sd)
        rows.append(
            {
                "model_id": model_id,
                "subset": subset,
                "term": term,
                "estimate": estimate,
                "robust_se": sd,
                "odds_ratio": _safe_exp(estimate),
                "ci95_low": estimate - 1.96 * sd,
                "ci95_high": estimate + 1.96 * sd,
                "p_value": float(pvalue),
            }
        )
    return summary, rows


def fit_first_repetition_hazards(
    annotated_steps: pd.DataFrame,
    traces: pd.DataFrame,
    config: FirstRepetitionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    controls = _present_controls(traces)
    kinds = ["exact", "transition"]
    if config.semantic_enabled:
        kinds.extend(["semantic", "combined"])
    summaries: list[dict[str, object]] = []
    coefficients: list[dict[str, object]] = []
    all_risks: list[pd.DataFrame] = []
    for kind in kinds:
        risk = build_risk_set(
            annotated_steps,
            traces,
            event_kind=kind,
            min_risk_step=(config.min_sentence_gap if kind in {"exact", "semantic", "combined"} else 0),
        )
        if risk.empty:
            continue
        risk["event_kind"] = kind
        all_risks.append(risk)
        specs = [
            (f"first_{kind}::people_only", "pooled", ["is_people", *controls]),
            (
                f"first_{kind}::task_spread",
                "pooled",
                ["is_people", "trace_z_task_context_spread", *controls],
            ),
            (
                f"first_{kind}::task_spread_set_interaction",
                "pooled",
                [
                    "is_people",
                    "trace_z_task_context_spread",
                    "trace_z_task_context_spread_x_people",
                    *controls,
                ],
            ),
            (
                f"first_{kind}::task_spread::people",
                "people",
                ["trace_z_task_context_spread", *controls],
            ),
            (
                f"first_{kind}::task_spread::numbers",
                "numbers",
                ["trace_z_task_context_spread", *controls],
            ),
        ]
        for model_id, subset, terms in specs:
            summary, rows = _fit_hazard_model(
                risk,
                model_id=model_id,
                subset=subset,
                terms=terms,
                spline_df=config.baseline_spline_df,
            )
            summary["event_kind"] = kind
            summaries.append(summary)
            for row in rows:
                row["event_kind"] = kind
                coefficients.append(row)
    return (
        pd.DataFrame(summaries),
        pd.DataFrame(coefficients),
        pd.concat(all_risks, ignore_index=True) if all_risks else pd.DataFrame(),
    )


def fit_incidence_models(
    traces: pd.DataFrame,
    config: FirstRepetitionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    controls = _present_controls(traces)
    outcomes = ["first_exact_repetition_any", "first_transition_repetition_any"]
    if config.semantic_enabled:
        outcomes.extend(["first_semantic_repetition_any", "first_combined_repetition_any"])
    summaries: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []
    random: list[dict[str, object]] = []
    for outcome in outcomes:
        label = outcome.removeprefix("first_").removesuffix("_repetition_any")
        specs = [
            (f"incidence::{label}::people_only", "pooled", ["is_people", *controls]),
            (
                f"incidence::{label}::task_spread",
                "pooled",
                ["is_people", "trace_z_task_context_spread", *controls],
            ),
            (
                f"incidence::{label}::interaction",
                "pooled",
                [
                    "is_people",
                    "trace_z_task_context_spread",
                    "trace_z_task_context_spread_x_people",
                    *controls,
                ],
            ),
            (
                f"incidence::{label}::people",
                "people",
                ["trace_z_task_context_spread", *controls],
            ),
            (
                f"incidence::{label}::numbers",
                "numbers",
                ["trace_z_task_context_spread", *controls],
            ),
        ]
        for model_id, subset, terms in specs:
            work = traces if subset == "pooled" else traces[traces["set"].eq(subset)].copy()
            summary, f_rows, r_rows = _fit_binomial_glmm(
                work,
                outcome=outcome,
                terms=terms,
                model_id=model_id,
                subset=subset,
            )
            summaries.append(summary)
            fixed.extend(f_rows)
            random.extend(r_rows)
    return pd.DataFrame(summaries), pd.DataFrame(fixed), pd.DataFrame(random)


def fit_escalation_models(
    traces: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "loop_detected" not in traces:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    controls = _present_controls(traces)
    work = traces[traces["first_exact_repetition_any"].eq(1)].copy()
    specs = [
        ("escalation::people_only", ["is_people", "first_exact_repetition_fraction", *controls]),
        (
            "escalation::task_spread",
            [
                "is_people",
                "trace_z_task_context_spread",
                "first_exact_repetition_fraction",
                *controls,
            ],
        ),
        (
            "escalation::interaction",
            [
                "is_people",
                "trace_z_task_context_spread",
                "trace_z_task_context_spread_x_people",
                "first_exact_repetition_fraction",
                *controls,
            ],
        ),
    ]
    summaries: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []
    random: list[dict[str, object]] = []
    for model_id, terms in specs:
        summary, f_rows, r_rows = _fit_binomial_glmm(
            work,
            outcome="loop_detected",
            terms=terms,
            model_id=model_id,
            subset="first_exact_repetition_traces",
        )
        summaries.append(summary)
        fixed.extend(f_rows)
        random.extend(r_rows)
    return pd.DataFrame(summaries), pd.DataFrame(fixed), pd.DataFrame(random)


def fit_first_repetition_process_accounting(
    traces: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "trace_correct" not in traces:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    controls = _present_controls(traces)
    traces = traces.copy()
    traces["first_exact_repetition_early_or_none"] = traces[
        "first_exact_repetition_early"
    ].fillna(0).astype(float)

    # Group A: identical rows for people-only, any-first-repetition and early-first-repetition.
    base_required = [
        "trace_correct",
        "is_people",
        "first_exact_repetition_any",
        "first_exact_repetition_early_or_none",
        *controls,
    ]
    base_sample = traces.dropna(subset=list(dict.fromkeys(base_required))).copy()
    # Group B: identical representation-complete rows for all spread comparisons.
    spread_required = [*base_required, "trace_z_task_context_spread"]
    spread_sample = traces.dropna(subset=list(dict.fromkeys(spread_required))).copy()

    specs: list[tuple[str, pd.DataFrame, list[str]]] = [
        ("accuracy_first_exact::baseline_cc", base_sample, ["is_people", *controls]),
        (
            "accuracy_first_exact::add_any_cc",
            base_sample,
            ["is_people", "first_exact_repetition_any", *controls],
        ),
        (
            "accuracy_first_exact::add_early_cc",
            base_sample,
            ["is_people", "first_exact_repetition_early_or_none", *controls],
        ),
        (
            "accuracy_first_exact_spread::baseline_cc",
            spread_sample,
            ["is_people", *controls],
        ),
        (
            "accuracy_first_exact_spread::add_spread_cc",
            spread_sample,
            ["is_people", "trace_z_task_context_spread", *controls],
        ),
        (
            "accuracy_first_exact_spread::add_any_cc",
            spread_sample,
            ["is_people", "first_exact_repetition_any", *controls],
        ),
        (
            "accuracy_first_exact_spread::spread_and_any_cc",
            spread_sample,
            [
                "is_people",
                "trace_z_task_context_spread",
                "first_exact_repetition_any",
                *controls,
            ],
        ),
    ]
    summaries: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []
    random: list[dict[str, object]] = []
    for model_id, sample, terms in specs:
        summary, f_rows, r_rows = _fit_binomial_glmm(
            sample,
            outcome="trace_correct",
            terms=terms,
            model_id=model_id,
            subset="pooled",
        )
        summaries.append(summary)
        fixed.extend(f_rows)
        random.extend(r_rows)

    fixed_df = pd.DataFrame(fixed)
    accounting_rows: list[dict[str, object]] = []
    groups = {
        "all_valid_traces": [
            "accuracy_first_exact::baseline_cc",
            "accuracy_first_exact::add_any_cc",
            "accuracy_first_exact::add_early_cc",
        ],
        "spread_complete_cases": [
            "accuracy_first_exact_spread::baseline_cc",
            "accuracy_first_exact_spread::add_spread_cc",
            "accuracy_first_exact_spread::add_any_cc",
            "accuracy_first_exact_spread::spread_and_any_cc",
        ],
    }
    for sample_label, model_ids in groups.items():
        betas: dict[str, float] = {}
        for model_id in model_ids:
            row = fixed_df[
                fixed_df["model_id"].eq(model_id) & fixed_df["term"].eq("is_people")
            ]
            if not row.empty:
                betas[model_id] = float(row.iloc[0]["posterior_mean"])
        if not betas:
            continue
        baseline_id = model_ids[0]
        baseline = betas.get(baseline_id, np.nan)
        for model_id in model_ids:
            beta = betas.get(model_id, np.nan)
            accounting_rows.append(
                {
                    "sample": sample_label,
                    "model_id": model_id,
                    "people_beta": beta,
                    "baseline_people_beta": baseline,
                    "change_from_baseline": beta - baseline,
                    "absolute_magnitude_reduction": abs(baseline) - abs(beta),
                    "proportional_magnitude_reduction": (
                        (abs(baseline) - abs(beta)) / abs(baseline)
                        if np.isfinite(baseline) and abs(baseline) > 1e-12
                        else np.nan
                    ),
                    "interpretation": "post-treatment process accounting; not causal mediation",
                }
            )
    return (
        pd.DataFrame(summaries),
        fixed_df,
        pd.DataFrame(random),
        pd.DataFrame(accounting_rows),
    )


def paired_bootstrap(
    traces: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    if "paired_trace_key" not in traces or repetitions <= 0:
        return pd.DataFrame()
    outcomes = [
        "first_exact_repetition_any",
        "first_exact_repetition_early",
        "first_transition_repetition_any",
    ]
    if "first_semantic_repetition_any" in traces:
        outcomes.append("first_semantic_repetition_any")
    pair_means = traces.pivot_table(
        index="paired_trace_key",
        columns="set",
        values=outcomes,
        aggfunc="mean",
    )
    valid_pairs = pair_means.dropna(how="all").index.to_numpy()
    if len(valid_pairs) == 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for outcome in outcomes:
        if (outcome, "people") not in pair_means or (outcome, "numbers") not in pair_means:
            continue
        differences = (
            pair_means[(outcome, "people")] - pair_means[(outcome, "numbers")]
        ).dropna()
        if differences.empty:
            continue
        values = differences.to_numpy(dtype=float)
        boot = np.empty(repetitions, dtype=float)
        for i in range(repetitions):
            boot[i] = float(rng.choice(values, size=len(values), replace=True).mean())
        observed = float(values.mean())
        rows.append(
            {
                "outcome": outcome,
                "pairs": int(len(values)),
                "people_minus_numbers": observed,
                "bootstrap_mean": float(boot.mean()),
                "bootstrap_q025": float(np.quantile(boot, 0.025)),
                "bootstrap_q975": float(np.quantile(boot, 0.975)),
                "fraction_bootstrap_positive": float(np.mean(boot > 0)),
                "two_sided_bootstrap_tail_probability": float(
                    min(1.0, 2.0 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
                ),
            }
        )
    return pd.DataFrame(rows)


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _load_semantic_model(config: FirstRepetitionConfig):
    if not config.semantic_enabled:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Semantic first-repetition analysis requires sentence-transformers. "
            "Install it or rerun with --no-semantic."
        ) from exc
    return SentenceTransformer(config.semantic_model)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse censored time to first substantive CoT repetition from v11.8 outputs."
    )
    parser.add_argument("--recurrence-dir", type=Path, required=True)
    parser.add_argument("--min-sentence-tokens", type=int, default=8)
    parser.add_argument("--min-sentence-gap", type=int, default=3)
    parser.add_argument("--baseline-spline-df", type=int, default=4)
    parser.add_argument("--early-fraction", type=float, default=0.25)
    parser.add_argument("--semantic-threshold", type=float, default=0.90)
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    semantic = parser.add_mutually_exclusive_group()
    semantic.add_argument("--semantic", dest="semantic", action="store_true")
    semantic.add_argument("--no-semantic", dest="semantic", action="store_false")
    parser.set_defaults(semantic=False)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    source = args.recurrence_dir
    trace_path = source / "recurrence_trace_analysis_sample.csv"
    steps_path = source / "recurrence_sentence_steps.csv"
    if not trace_path.exists():
        raise FileNotFoundError(f"Missing v11.8 trace sample: {trace_path}")
    if not steps_path.exists():
        raise FileNotFoundError(f"Missing v11.8 sentence steps: {steps_path}")

    traces = pd.read_csv(trace_path, low_memory=False)
    steps = pd.read_csv(steps_path, low_memory=False)
    config = FirstRepetitionConfig(
        min_sentence_tokens=args.min_sentence_tokens,
        min_sentence_gap=args.min_sentence_gap,
        semantic_enabled=args.semantic,
        semantic_threshold=args.semantic_threshold,
        semantic_model=args.semantic_model,
        baseline_spline_df=args.baseline_spline_df,
        early_fraction=args.early_fraction,
    )
    semantic_model = _load_semantic_model(config)
    annotated_steps, first_summary = annotate_first_repetitions(
        steps,
        config,
        semantic_model=semantic_model,
    )
    enriched = traces.merge(first_summary, on="trace_id", how="left", validate="one_to_one")
    valid_reasoning = pd.Series(True, index=enriched.index)
    if "reasoning_tokens" in enriched:
        valid_reasoning &= pd.to_numeric(enriched["reasoning_tokens"], errors="coerce").ge(20)
    valid_exact = (
        pd.to_numeric(enriched["first_repetition_valid_exact_risk"], errors="coerce").eq(1)
        & valid_reasoning
    )
    valid_transition = (
        pd.to_numeric(enriched["first_repetition_valid_transition_risk"], errors="coerce").eq(1)
        & valid_reasoning
    )
    exact_labels = ["exact"] + (["semantic", "combined"] if config.semantic_enabled else [])
    for label in exact_labels:
        for suffix in ("any", "early"):
            column = f"first_{label}_repetition_{suffix}"
            if column in enriched:
                enriched.loc[~valid_exact, column] = np.nan
    for suffix in ("any", "early"):
        column = f"first_transition_repetition_{suffix}"
        if column in enriched:
            enriched.loc[~valid_transition, column] = np.nan
    enriched["first_repetition_valid_analysis"] = valid_exact.astype(int)

    incidence_models, incidence_fixed, incidence_random = fit_incidence_models(enriched, config)
    hazard_models, hazard_fixed, risk_sets = fit_first_repetition_hazards(
        annotated_steps,
        enriched,
        config,
    )
    escalation_models, escalation_fixed, escalation_random = fit_escalation_models(enriched)
    process_models, process_fixed, process_random, process_summary = (
        fit_first_repetition_process_accounting(enriched)
    )
    bootstrap = paired_bootstrap(
        enriched,
        repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write(enriched, output / "first_repetition_trace_sample.csv")
    _write(annotated_steps, output / "first_repetition_sentence_steps.csv")
    _write(risk_sets, output / "first_repetition_risk_sets.csv")
    _write(incidence_models, output / "first_repetition_incidence_models.csv")
    _write(incidence_fixed, output / "first_repetition_incidence_fixed_effects.csv")
    _write(incidence_random, output / "first_repetition_incidence_random_effects.csv")
    _write(hazard_models, output / "first_repetition_hazard_models.csv")
    _write(hazard_fixed, output / "first_repetition_hazard_coefficients.csv")
    _write(escalation_models, output / "first_repetition_escalation_models.csv")
    _write(escalation_fixed, output / "first_repetition_escalation_fixed_effects.csv")
    _write(escalation_random, output / "first_repetition_escalation_random_effects.csv")
    _write(process_models, output / "first_repetition_process_models.csv")
    _write(process_fixed, output / "first_repetition_process_fixed_effects.csv")
    _write(process_random, output / "first_repetition_process_random_effects.csv")
    _write(process_summary, output / "first_repetition_process_accounting.csv")
    _write(bootstrap, output / "first_repetition_pair_bootstrap.csv")

    metadata = {
        "module": "analysis.semantic_ambiguity.cot_first_repetition",
        "source_recurrence_dir": str(source),
        "config": config.__dict__,
        "traces": int(enriched["trace_id"].nunique()),
        "sentence_steps": int(len(annotated_steps)),
        "primary_event": "first exact substantive sentence recurrence",
        "risk_set": "eligible substantive sentences through first event; non-events right-censored at final eligible sentence",
        "baseline_hazard": f"cubic B-spline of log(1 + eligible risk step), df={config.baseline_spline_df}",
        "cluster": "paired_trace_key when available, otherwise trace_id",
        "guardrails": [
            "The first-repetition models separate recurrence onset from escalation to a severe loop.",
            "Task-spread associations are observational.",
            "Accuracy attenuation is post-treatment process accounting, not causal mediation.",
            "Semantic thresholds require sensitivity analysis and are secondary to exact substantive recurrence.",
        ],
    }
    (output / "first_repetition_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
