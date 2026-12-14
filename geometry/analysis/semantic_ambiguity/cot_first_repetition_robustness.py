from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis.semantic_ambiguity.cot_recurrence_mechanism import (
    JoinSpec,
    _standardise_decision_columns,
    choose_join_spec,
)


def _normalise_item(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    # CSV round-trips sometimes turn integer labels into floats.
    try:
        number = float(text)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def _first_existing(frame: pd.DataFrame, names: Sequence[str]) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def _canonical_join_value(value: object) -> object:
    """Canonicalise CSV join identifiers without converting missing values to strings."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    try:
        number = float(text)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def _normalise_join_columns(
    traces: pd.DataFrame, decisions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Give all candidate trace/decision join keys identical string dtypes.

    Pandas refuses merges such as int64 ``task_desc_id`` versus object/string.
    This commonly occurs after the v11.8.1 trace table is round-tripped through
    CSV while the multidimensional table is standardised to strings.
    """
    traces = traces.copy()
    decisions = decisions.copy()
    candidate_columns = (
        "set",
        "graph_key",
        "analysis_condition",
        "task_desc_id",
        "graph_description_order",
        "output_format",
    )
    audit_rows: list[dict[str, object]] = []
    for column in candidate_columns:
        if column not in traces.columns or column not in decisions.columns:
            continue
        trace_dtype_before = str(traces[column].dtype)
        decision_dtype_before = str(decisions[column].dtype)
        traces[column] = traces[column].map(_canonical_join_value).astype("string")
        decisions[column] = decisions[column].map(_canonical_join_value).astype("string")
        audit_rows.append({
            "column": column,
            "trace_dtype_before": trace_dtype_before,
            "decision_dtype_before": decision_dtype_before,
            "trace_dtype_after": str(traces[column].dtype),
            "decision_dtype_after": str(decisions[column].dtype),
        })
    return traces, decisions, pd.DataFrame(audit_rows)


def reconstruct_item_exposures(
    traces: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    early_decisions: int,
    preferred_join_spec: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the first and first-N representation items to each trace.

    The join specification is selected with exactly the same helper used by v11.8.
    Item identifiers are prefixed by set, preventing a numeric string and a person
    name from ever sharing a bootstrap cluster accidentally.
    """
    decisions = _standardise_decision_columns(decisions)
    traces = traces.copy()
    traces, decisions, dtype_audit = _normalise_join_columns(traces, decisions)
    if "set" not in traces or "set" not in decisions:
        raise KeyError("Both trace and multidimensional tables must contain 'set'.")
    item_col = _first_existing(decisions, ("item_key", "item", "label", "node_label"))
    if item_col is None:
        raise KeyError(
            "Could not identify an item column in the multidimensional sample; "
            "expected one of item_key, item, label, node_label."
        )
    automatic_spec, join_audit = choose_join_spec(traces, decisions)
    spec = automatic_spec
    selection_source = "automatic"
    if preferred_join_spec:
        columns = tuple(part for part in str(preferred_join_spec).split("+") if part)
        if columns and all(column in traces.columns and column in decisions.columns for column in columns):
            spec = JoinSpec(columns, columns, "+".join(columns))
            selection_source = "v11.8_recurrence_metadata"
        else:
            selection_source = "automatic_preferred_unavailable"
    work = decisions.copy()
    if "decision_index" in work:
        work["_decision_index"] = pd.to_numeric(work["decision_index"], errors="coerce")
    elif "z_decision_index" in work:
        work["_decision_index"] = pd.to_numeric(work["z_decision_index"], errors="coerce")
    else:
        work["_decision_index"] = work.groupby(
            list(spec.decision_columns), dropna=False
        ).cumcount()

    rows: list[dict[str, object]] = []
    for key, group in work.groupby(list(spec.decision_columns), dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = {column: value for column, value in zip(spec.decision_columns, key)}
        early = group.sort_values("_decision_index").head(max(1, int(early_decisions))).copy()
        set_name = str(early["set"].iloc[0])
        if item_col == "item_key":
            keys = [str(value) for value in early[item_col] if pd.notna(value)]
            keys = [value if "::" in value else f"{set_name}::{_normalise_item(value)}" for value in keys]
        else:
            keys = [f"{set_name}::{_normalise_item(value)}" for value in early[item_col] if _normalise_item(value)]
        # Preserve decision order but remove duplicates.
        keys = list(dict.fromkeys(keys))
        row["primary_item_key"] = keys[0] if keys else np.nan
        row["early_item_keys"] = "|".join(keys)
        row["early_item_count"] = len(keys)
        if "z_task_context_spread" in early:
            row["reconstructed_early_task_spread_raw"] = float(
                pd.to_numeric(early["z_task_context_spread"], errors="coerce").mean()
            )
        rows.append(row)

    exposure = pd.DataFrame(rows)
    merged = traces.merge(
        exposure,
        left_on=list(spec.trace_columns),
        right_on=list(spec.decision_columns),
        how="left",
        suffixes=("", "__decision"),
    )
    join_audit = join_audit.copy()
    join_audit["selected"] = join_audit["join_spec"].eq(spec.label)
    join_audit["selection_source"] = selection_source
    join_audit["preferred_join_spec"] = preferred_join_spec or ""
    join_audit["trace_rows"] = len(traces)
    join_audit["matched_primary_item_rate"] = float(merged["primary_item_key"].notna().mean())
    if not dtype_audit.empty:
        dtype_summary = ";".join(
            f"{row.column}:{row.trace_dtype_before}/{row.decision_dtype_before}->string/string"
            for row in dtype_audit.itertuples(index=False)
        )
    else:
        dtype_summary = ""
    join_audit["join_dtype_normalisation"] = dtype_summary
    return merged, join_audit


def _split_items(value: object) -> tuple[str, ...]:
    if pd.isna(value):
        return tuple()
    return tuple(dict.fromkeys(part for part in str(value).split("|") if part))


def build_discordant_pair_table(traces: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "paired_trace_key",
        "set",
        "first_exact_repetition_any",
        "trace_z_task_context_spread",
        "primary_item_key",
        "early_item_keys",
    }
    missing = sorted(required.difference(traces.columns))
    if missing:
        raise KeyError(f"Trace table is missing required columns: {missing}")

    use = traces.copy()
    if "first_repetition_valid_analysis" in use:
        use = use[pd.to_numeric(use["first_repetition_valid_analysis"], errors="coerce").eq(1)]
    use = use[use["set"].isin(["people", "numbers"])].copy()
    use["first_exact_repetition_any"] = pd.to_numeric(
        use["first_exact_repetition_any"], errors="coerce"
    )
    use["trace_z_task_context_spread"] = pd.to_numeric(
        use["trace_z_task_context_spread"], errors="coerce"
    )
    use = use.dropna(
        subset=[
            "paired_trace_key",
            "first_exact_repetition_any",
            "trace_z_task_context_spread",
            "primary_item_key",
        ]
    )
    cell_counts = use.groupby(["paired_trace_key", "set"]).size()
    valid_keys = cell_counts[cell_counts.eq(1)].reset_index().groupby("paired_trace_key")["set"].nunique()
    valid_keys = valid_keys[valid_keys.eq(2)].index
    use = use[use["paired_trace_key"].isin(valid_keys)].copy()

    wide = use.pivot(index="paired_trace_key", columns="set")
    rows: list[dict[str, object]] = []
    for key in wide.index:
        yp = float(wide.loc[key, ("first_exact_repetition_any", "people")])
        yn = float(wide.loc[key, ("first_exact_repetition_any", "numbers")])
        sp = float(wide.loc[key, ("trace_z_task_context_spread", "people")])
        sn = float(wide.loc[key, ("trace_z_task_context_spread", "numbers")])
        pp = str(wide.loc[key, ("primary_item_key", "people")])
        pn = str(wide.loc[key, ("primary_item_key", "numbers")])
        ep = str(wide.loc[key, ("early_item_keys", "people")])
        en = str(wide.loc[key, ("early_item_keys", "numbers")])
        rows.append(
            {
                "paired_trace_key": key,
                "people_event": yp,
                "numbers_event": yn,
                "discordant": int(yp != yn),
                # For discordant pairs, direction=1 means people repeated and numbers did not.
                "direction_people_event": yp if yp != yn else np.nan,
                "spread_people": sp,
                "spread_numbers": sn,
                "spread_delta_people_minus_numbers": sp - sn,
                "people_primary_item": pp,
                "numbers_primary_item": pn,
                "people_early_items": ep,
                "numbers_early_items": en,
            }
        )
    pairs = pd.DataFrame(rows)
    audit = pd.DataFrame(
        [
            {
                "matched_complete_pairs": int(len(pairs)),
                "discordant_pairs": int(pairs["discordant"].sum()) if not pairs.empty else 0,
                "people_only_event_pairs": int(
                    ((pairs["people_event"] == 1) & (pairs["numbers_event"] == 0)).sum()
                ) if not pairs.empty else 0,
                "numbers_only_event_pairs": int(
                    ((pairs["people_event"] == 0) & (pairs["numbers_event"] == 1)).sum()
                ) if not pairs.empty else 0,
                "people_primary_items": int(pairs["people_primary_item"].nunique()) if not pairs.empty else 0,
                "numbers_primary_items": int(pairs["numbers_primary_item"].nunique()) if not pairs.empty else 0,
                "people_early_items": len(
                    {item for value in pairs.get("people_early_items", []) for item in _split_items(value)}
                ),
                "numbers_early_items": len(
                    {item for value in pairs.get("numbers_early_items", []) for item in _split_items(value)}
                ),
            }
        ]
    )
    return pairs, audit


def _fit_pair_logit(
    pairs: pd.DataFrame,
    *,
    weights: np.ndarray | None = None,
    include_interaction: bool = False,
) -> dict[str, float | int | str]:
    work = pairs[pairs["discordant"].eq(1)].copy()
    if weights is not None:
        work["_weight"] = np.asarray(weights, dtype=float)[pairs["discordant"].to_numpy(dtype=bool)]
        work = work[work["_weight"] > 1e-12].copy()
    else:
        work["_weight"] = 1.0
    columns = ["spread_delta_people_minus_numbers"]
    if include_interaction:
        # Conditional-pair parameterisation:
        # beta_delta is the common/numeric spread slope and beta_people_spread
        # is the people-specific deviation because X_people*People - X_number*0 = X_people.
        columns.append("spread_people")
    work = work.dropna(subset=["direction_people_event", *columns, "_weight"])
    result: dict[str, float | int | str] = {
        "status": "insufficient",
        "discordant_pairs_used": int(len(work)),
        "effective_weight": float(work["_weight"].sum()) if not work.empty else 0.0,
    }
    if len(work) < 20 or work["direction_people_event"].nunique() < 2:
        return result
    x = sm.add_constant(work[columns].astype(float), has_constant="add")
    try:
        fit = sm.GLM(
            work["direction_people_event"].astype(float),
            x,
            family=sm.families.Binomial(),
            freq_weights=work["_weight"].astype(float),
        ).fit(cov_type="HC1")
    except Exception as exc:
        result["status"] = f"fit_error:{type(exc).__name__}"
        return result
    result["status"] = "ok"
    for term in x.columns:
        beta = float(fit.params[term])
        se = float(fit.bse[term])
        result[f"beta__{term}"] = beta
        result[f"se__{term}"] = se
        result[f"ci95_low__{term}"] = beta - 1.96 * se
        result[f"ci95_high__{term}"] = beta + 1.96 * se
        result[f"odds_ratio__{term}"] = float(np.exp(np.clip(beta, -700, 700)))
        result[f"p_value__{term}"] = float(fit.pvalues[term])
    return result


def _item_universes(pairs: pd.DataFrame, exposure_scheme: str) -> tuple[list[str], list[str]]:
    if exposure_scheme == "primary":
        people = sorted(pairs["people_primary_item"].dropna().astype(str).unique())
        numbers = sorted(pairs["numbers_primary_item"].dropna().astype(str).unique())
    else:
        people = sorted({item for value in pairs["people_early_items"] for item in _split_items(value)})
        numbers = sorted({item for value in pairs["numbers_early_items"] for item in _split_items(value)})
    return people, numbers


def _trace_side_weight(value: object, counts: dict[str, int], scheme: str) -> float:
    items = _split_items(value) if scheme == "early_exposure" else (str(value),)
    if not items:
        return 0.0
    return float(np.mean([counts.get(item, 0) for item in items]))


def _bootstrap_batch(payload: dict[str, object]) -> list[dict[str, object]]:
    pairs = payload["pairs"]
    assert isinstance(pairs, pd.DataFrame)
    people_items = list(payload["people_items"])
    number_items = list(payload["number_items"])
    exposure_scheme = str(payload["exposure_scheme"])
    start = int(payload["start"])
    repetitions = int(payload["repetitions"])
    rng = np.random.default_rng(int(payload["seed"]))
    p_source = "people_primary_item" if exposure_scheme == "primary" else "people_early_items"
    n_source = "numbers_primary_item" if exposure_scheme == "primary" else "numbers_early_items"
    rows: list[dict[str, object]] = []
    for local_i in range(repetitions):
        p_draw = rng.choice(people_items, size=len(people_items), replace=True)
        n_draw = rng.choice(number_items, size=len(number_items), replace=True)
        p_counts = pd.Series(p_draw).value_counts().to_dict()
        n_counts = pd.Series(n_draw).value_counts().to_dict()
        p_weight = pairs[p_source].map(
            lambda value: _trace_side_weight(value, p_counts, exposure_scheme)
        ).to_numpy(dtype=float)
        n_weight = pairs[n_source].map(
            lambda value: _trace_side_weight(value, n_counts, exposure_scheme)
        ).to_numpy(dtype=float)
        weights = p_weight * n_weight
        fit = _fit_pair_logit(pairs, weights=weights)
        rows.append(
            {
                "exposure_scheme": exposure_scheme,
                "repetition": start + local_i,
                "status": fit.get("status"),
                "discordant_pairs_used": fit.get("discordant_pairs_used", 0),
                "effective_weight": fit.get("effective_weight", 0.0),
                "spread_beta": fit.get("beta__spread_delta_people_minus_numbers", np.nan),
                "people_intercept_beta": fit.get("beta__const", np.nan),
            }
        )
    return rows


def item_bootstrap(
    pairs: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
    exposure_scheme: str,
    jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    people_items, number_items = _item_universes(pairs, exposure_scheme)
    if not people_items or not number_items:
        return pd.DataFrame(), pd.DataFrame()
    observed = _fit_pair_logit(pairs)
    observed_beta = float(observed.get("beta__spread_delta_people_minus_numbers", np.nan))
    workers = (os.cpu_count() or 1) if int(jobs) == -1 else max(1, int(jobs))
    workers = min(workers, max(1, int(repetitions)))
    batch_size = max(20, int(math.ceil(int(repetitions) / max(1, workers * 4))))
    seed_sequence = np.random.SeedSequence(seed)
    batches: list[dict[str, object]] = []
    starts = list(range(0, int(repetitions), batch_size))
    child_seeds = seed_sequence.spawn(len(starts))
    for start_i, child in zip(starts, child_seeds):
        batches.append(
            {
                "pairs": pairs,
                "people_items": people_items,
                "number_items": number_items,
                "exposure_scheme": exposure_scheme,
                "start": start_i,
                "repetitions": min(batch_size, int(repetitions) - start_i),
                "seed": int(child.generate_state(1)[0]),
            }
        )
    if workers == 1 or len(batches) == 1:
        rows = [row for payload in batches for row in _bootstrap_batch(payload)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            rows = [
                row
                for batch_rows in executor.map(_bootstrap_batch, batches)
                for row in batch_rows
            ]
    draws = pd.DataFrame(rows)
    valid = pd.to_numeric(draws["spread_beta"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(valid):
        tail = min(1.0, 2.0 * min(float(np.mean(valid <= 0)), float(np.mean(valid >= 0))))
        summary = pd.DataFrame(
            [
                {
                    "exposure_scheme": exposure_scheme,
                    "people_items": len(people_items),
                    "number_items": len(number_items),
                    "requested_repetitions": int(repetitions),
                    "valid_repetitions": int(len(valid)),
                    "observed_spread_beta": observed_beta,
                    "bootstrap_median": float(np.median(valid)),
                    "bootstrap_mean": float(np.mean(valid)),
                    "bootstrap_q025": float(np.quantile(valid, 0.025)),
                    "bootstrap_q975": float(np.quantile(valid, 0.975)),
                    "fraction_positive": float(np.mean(valid > 0)),
                    "fraction_same_sign_as_observed": float(np.mean(np.sign(valid) == np.sign(observed_beta))),
                    "two_sided_zero_tail_probability": tail,
                }
            ]
        )
    else:
        summary = pd.DataFrame()
    return draws, summary


def leave_one_item_out(pairs: pd.DataFrame, *, scheme: str) -> pd.DataFrame:
    observed = _fit_pair_logit(pairs)
    observed_beta = float(observed.get("beta__spread_delta_people_minus_numbers", np.nan))
    rows: list[dict[str, object]] = []
    for set_name, primary_col, early_col in (
        ("people", "people_primary_item", "people_early_items"),
        ("numbers", "numbers_primary_item", "numbers_early_items"),
    ):
        source = primary_col if scheme == "primary" else early_col
        items = (
            sorted(pairs[source].dropna().astype(str).unique())
            if scheme == "primary"
            else sorted({item for value in pairs[source] for item in _split_items(value)})
        )
        for item in items:
            if scheme == "primary":
                keep = ~pairs[source].astype(str).eq(item)
            else:
                keep = ~pairs[source].map(lambda value: item in _split_items(value))
            fit = _fit_pair_logit(pairs[keep].copy())
            beta = float(fit.get("beta__spread_delta_people_minus_numbers", np.nan))
            rows.append(
                {
                    "scheme": scheme,
                    "omitted_set": set_name,
                    "omitted_item": item,
                    "pairs_removed": int((~keep).sum()),
                    "discordant_pairs_remaining": int(fit.get("discordant_pairs_used", 0)),
                    "status": fit.get("status"),
                    "observed_spread_beta": observed_beta,
                    "leave_out_spread_beta": beta,
                    "change_from_observed": beta - observed_beta,
                    "same_sign_as_observed": int(np.sign(beta) == np.sign(observed_beta)) if np.isfinite(beta) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def summarise_leave_one_out(rows: pd.DataFrame) -> pd.DataFrame:
    summaries: list[dict[str, object]] = []
    if rows.empty:
        return pd.DataFrame()
    for (scheme, omitted_set), group in rows.groupby(["scheme", "omitted_set"]):
        values = pd.to_numeric(group["leave_out_spread_beta"], errors="coerce").dropna()
        changes = pd.to_numeric(group["change_from_observed"], errors="coerce").dropna()
        summaries.append(
            {
                "scheme": scheme,
                "omitted_set": omitted_set,
                "items": int(len(group)),
                "valid_fits": int(len(values)),
                "observed_spread_beta": float(group["observed_spread_beta"].iloc[0]),
                "min_leave_out_beta": float(values.min()) if len(values) else np.nan,
                "max_leave_out_beta": float(values.max()) if len(values) else np.nan,
                "fraction_positive": float(np.mean(values > 0)) if len(values) else np.nan,
                "max_absolute_change": float(np.max(np.abs(changes))) if len(changes) else np.nan,
            }
        )
    return pd.DataFrame(summaries)


def _context(steps: pd.DataFrame, trace_id: object, sentence_index: int, radius: int) -> str:
    group = steps[steps["trace_id"].eq(trace_id)].sort_values("sentence_index")
    selected = group[
        pd.to_numeric(group["sentence_index"], errors="coerce").between(
            int(sentence_index) - radius, int(sentence_index) + radius
        )
    ]
    return "\n".join(
        f"[{int(row.sentence_index)}] {row.sentence_text}"
        for row in selected.itertuples(index=False)
    )


def build_detector_audit(
    traces: pd.DataFrame,
    steps: pd.DataFrame,
    *,
    per_stratum: int,
    seed: int,
    context_radius: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    events = traces[pd.to_numeric(traces["first_exact_repetition_any"], errors="coerce").eq(1)].copy()
    events["audit_correct"] = pd.to_numeric(events.get("trace_correct", np.nan), errors="coerce").fillna(-1).astype(int)
    events["audit_early"] = pd.to_numeric(events.get("first_exact_repetition_early", 0), errors="coerce").fillna(0).astype(int)
    sampled: list[pd.DataFrame] = []
    for _, group in events.groupby(["set", "audit_correct", "audit_early"], dropna=False):
        n = min(int(per_stratum), len(group))
        if n:
            sampled.append(group.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1))))
    selected = pd.concat(sampled, ignore_index=True) if sampled else pd.DataFrame()
    step_index = steps.set_index(["trace_id", "sentence_index"], drop=False)
    rows: list[dict[str, object]] = []
    for audit_id, row in enumerate(selected.itertuples(index=False), start=1):
        onset = int(getattr(row, "first_exact_repetition_sentence"))
        current = step_index.loc[(row.trace_id, onset)]
        if isinstance(current, pd.DataFrame):
            current = current.iloc[0]
        prior_value = current.get("first_exact_prior_sentence", np.nan)
        prior = int(prior_value) if pd.notna(prior_value) else -1
        prior_text = ""
        if prior >= 0 and (row.trace_id, prior) in step_index.index:
            prior_row = step_index.loc[(row.trace_id, prior)]
            if isinstance(prior_row, pd.DataFrame):
                prior_row = prior_row.iloc[0]
            prior_text = str(prior_row["sentence_text"])
        rows.append(
            {
                "audit_id": audit_id,
                "trace_id": row.trace_id,
                "paired_trace_key": getattr(row, "paired_trace_key", ""),
                "set": row.set,
                "trace_correct": getattr(row, "trace_correct", np.nan),
                "severe_loop": getattr(row, "loop_detected", np.nan),
                "task_spread": getattr(row, "trace_z_task_context_spread", np.nan),
                "early_repetition": getattr(row, "first_exact_repetition_early", np.nan),
                "prior_sentence_index": prior,
                "repeated_sentence_index": onset,
                "prior_sentence": prior_text,
                "repeated_sentence": str(current["sentence_text"]),
                "local_context": _context(steps, row.trace_id, onset, context_radius),
                "human_valid_substantive_recurrence": "",
                "human_same_planning_state": "",
                "human_benign_recap": "",
                "human_recurrence_type": "",
                "human_notes": "",
            }
        )
    audit = pd.DataFrame(rows)

    # Matched discordant pairs are the most diagnostic examples for the names effect.
    pair_wide = traces.pivot_table(
        index="paired_trace_key",
        columns="set",
        values="first_exact_repetition_any",
        aggfunc="first",
    ).dropna()
    discordant = pair_wide[pair_wide["people"].ne(pair_wide["numbers"])].copy()
    if len(discordant) > per_stratum * 4:
        discordant = discordant.sample(
            n=per_stratum * 4, random_state=int(rng.integers(0, 2**31 - 1))
        )
    contrast_rows: list[dict[str, object]] = []
    for pair_key in discordant.index:
        record: dict[str, object] = {"paired_trace_key": pair_key}
        for set_name in ("numbers", "people"):
            trace_row = traces[
                traces["paired_trace_key"].eq(pair_key) & traces["set"].eq(set_name)
            ].iloc[0]
            prefix = set_name
            record[f"{prefix}_trace_id"] = trace_row["trace_id"]
            record[f"{prefix}_event"] = trace_row["first_exact_repetition_any"]
            record[f"{prefix}_correct"] = trace_row.get("trace_correct", np.nan)
            record[f"{prefix}_task_spread"] = trace_row.get("trace_z_task_context_spread", np.nan)
            if trace_row["first_exact_repetition_any"] == 1:
                onset = int(trace_row["first_exact_repetition_sentence"])
                record[f"{prefix}_event_context"] = _context(
                    steps, trace_row["trace_id"], onset, context_radius
                )
            else:
                record[f"{prefix}_event_context"] = "NO EXACT SUBSTANTIVE RECURRENCE"
        record["human_people_recurrence_more_substantive"] = ""
        record["human_notes"] = ""
        contrast_rows.append(record)
    return audit, pd.DataFrame(contrast_rows)


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit exact CoT recurrence and test task spread with item-aware matched-pair robustness analyses."
    )
    parser.add_argument("--first-repetition-dir", type=Path, required=True)
    parser.add_argument("--multidimensional-dir", type=Path, required=True)
    parser.add_argument("--multidimensional-file", default="multidimensional_common_sample.csv")
    parser.add_argument("--early-decisions", type=int, default=3)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--audit-per-stratum", type=int, default=15)
    parser.add_argument("--audit-context-radius", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    first_dir = args.first_repetition_dir.expanduser().resolve()
    multi_dir = args.multidimensional_dir.expanduser().resolve()
    trace_path = first_dir / "first_repetition_trace_sample.csv"
    steps_path = first_dir / "first_repetition_sentence_steps.csv"
    decision_path = multi_dir / args.multidimensional_file
    for path in (trace_path, steps_path, decision_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    traces = pd.read_csv(trace_path, low_memory=False)
    steps = pd.read_csv(steps_path, low_memory=False)
    decisions = pd.read_csv(decision_path, low_memory=False)
    preferred_join_spec = None
    first_metadata_path = first_dir / "first_repetition_metadata.json"
    if first_metadata_path.exists():
        try:
            first_metadata = json.loads(first_metadata_path.read_text(encoding="utf-8"))
            recurrence_dir = Path(first_metadata.get("source_recurrence_dir", "")).expanduser()
            recurrence_metadata_path = recurrence_dir / "recurrence_metadata.json"
            if recurrence_metadata_path.exists():
                recurrence_metadata = json.loads(
                    recurrence_metadata_path.read_text(encoding="utf-8")
                )
                preferred_join_spec = recurrence_metadata.get("join_spec")
        except (OSError, ValueError, TypeError):
            preferred_join_spec = None
    enriched, join_audit = reconstruct_item_exposures(
        traces,
        decisions,
        early_decisions=args.early_decisions,
        preferred_join_spec=preferred_join_spec,
    )
    pairs, pair_audit = build_discordant_pair_table(enriched)
    observed_common = _fit_pair_logit(pairs)
    observed_interaction = _fit_pair_logit(pairs, include_interaction=True)
    observed = pd.DataFrame(
        [
            {"model": "matched_pair_common_spread", **observed_common},
            {"model": "matched_pair_set_interaction", **observed_interaction},
        ]
    )

    all_draws: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []
    for offset, scheme in enumerate(("primary", "early_exposure")):
        draws, summary = item_bootstrap(
            pairs,
            repetitions=args.bootstrap_repetitions,
            seed=args.seed + 1000 * offset,
            exposure_scheme=scheme,
            jobs=args.jobs,
        )
        all_draws.append(draws)
        all_summaries.append(summary)
    bootstrap_draws = pd.concat(all_draws, ignore_index=True) if all_draws else pd.DataFrame()
    bootstrap_summary = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()

    loo = pd.concat(
        [leave_one_item_out(pairs, scheme="primary"), leave_one_item_out(pairs, scheme="early_exposure")],
        ignore_index=True,
    )
    loo_summary = summarise_leave_one_out(loo)
    detector_audit, pair_contrast_audit = build_detector_audit(
        enriched,
        steps,
        per_stratum=args.audit_per_stratum,
        seed=args.seed,
        context_radius=args.audit_context_radius,
    )

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    _write(enriched, output / "first_repetition_trace_items.csv")
    _write(join_audit, output / "first_repetition_item_join_audit.csv")
    _write(pair_audit, output / "first_repetition_pair_item_audit.csv")
    _write(pairs, output / "first_repetition_discordant_pair_table.csv")
    _write(observed, output / "first_repetition_matched_pair_models.csv")
    _write(bootstrap_summary, output / "first_repetition_item_bootstrap_summary.csv")
    _write(bootstrap_draws, output / "first_repetition_item_bootstrap_draws.csv")
    _write(loo, output / "first_repetition_leave_one_item_out.csv")
    _write(loo_summary, output / "first_repetition_leave_one_item_out_summary.csv")
    _write(detector_audit, output / "first_repetition_detector_audit.csv")
    _write(pair_contrast_audit, output / "first_repetition_pair_contrast_audit.csv")

    metadata = {
        "module": "analysis.semantic_ambiguity.cot_first_repetition_robustness",
        "first_repetition_dir": str(first_dir),
        "multidimensional_file": str(decision_path),
        "early_decisions": args.early_decisions,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "jobs": args.jobs,
        "bootstrap_design": (
            "People and number item inventories are resampled independently within set. "
            "Pair weights are the product of side-specific item multiplicities. The primary scheme "
            "uses the first representation-bearing item; the early-exposure scheme averages "
            "multiplicities across all first-N exposed items."
        ),
        "matched_pair_model": (
            "Conditional logistic equivalent on recurrence-discordant literal trace pairs: "
            "direction(people event) ~ intercept + people-minus-numbers task-spread difference."
        ),
        "guardrails": [
            "The item bootstrap is an inventory-robustness analysis, not a causal mediation test.",
            "The primary-item bootstrap is statistically cleaner; early-exposure weighting is a multi-membership sensitivity analysis.",
            "Manual detector audit is required before interpreting exact sentence recurrence as planning-state recurrence.",
            "A pooled positive spread coefficient without stable item-bootstrap and leave-item-out support remains exploratory.",
        ],
    }
    (output / "first_repetition_robustness_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
