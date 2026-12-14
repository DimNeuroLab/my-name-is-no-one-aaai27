from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .agnostic_representation_selection import (
    OUTCOME,
    HyperParameters,
    _categorical_controls,
    _eligible_in_training,
    _fit_pipeline,
    _item_equal_weights,
    _materialise_derived,
    _numeric_controls,
    _outer_splits,
    _pipeline,
    _tune,
    _weighted_metrics,
)


DEFAULT_CANDIDATES = (
    "z_task_context_spread",
    "z_external_masked_all_context_spread",
    "z_external_masked_target_hubness",
    "z_external_masked_target_connectedness",
    "z_energy_distance",
    "z_knn_mixing",
)

PREDICTION_COLUMNS = (
    "baseline_common_matched",
    "common_tuned",
    "baseline_interaction_matched",
    "common_interaction_matched",
    "interaction_tuned",
)

COMPARISONS = {
    "common_minus_baseline": (
        "common_tuned",
        "baseline_common_matched",
    ),
    "interaction_minus_common": (
        "interaction_tuned",
        "common_interaction_matched",
    ),
    "interaction_minus_baseline": (
        "interaction_tuned",
        "baseline_interaction_matched",
    ),
    "interaction_minus_independently_tuned_common": (
        "interaction_tuned",
        "common_tuned",
    ),
}


def _parse_float_list(text: str) -> list[float]:
    values = [float(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one numeric value.")
    return values


def _parse_candidate_list(values: Sequence[str] | None) -> list[str]:
    if not values:
        return list(DEFAULT_CANDIDATES)
    result: list[str] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part and part not in result:
                result.append(part)
    if not result:
        raise ValueError("No candidate variables were supplied.")
    return result


def _interaction_name(candidate: str) -> str:
    return f"{candidate}__x_people"


def _materialise_interactions(data: pd.DataFrame, candidates: Sequence[str]) -> pd.DataFrame:
    frame = data.copy()
    people = frame["set"].eq("people").astype(float)
    for candidate in candidates:
        if candidate not in frame:
            continue
        frame[_interaction_name(candidate)] = (
            pd.to_numeric(frame[candidate], errors="coerce") * people
        )
    return frame


def _load_source(source: Path, candidates: Sequence[str]) -> pd.DataFrame:
    data = _materialise_derived(pd.read_csv(source, low_memory=False))
    if OUTCOME not in data:
        raise KeyError(f"Missing outcome column: {OUTCOME}")
    if "source_row_id" not in data:
        data["source_row_id"] = np.arange(len(data), dtype=np.int64)
    missing = [column for column in candidates if column not in data]
    if missing:
        raise KeyError(f"Missing requested candidate columns: {missing}")
    return _materialise_interactions(data, candidates)


def _input_restriction_audit(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, object]] = []
    failures: list[str] = []

    sets = sorted(data["set"].dropna().astype(str).unique().tolist())
    ok_sets = sets == ["numbers", "people"]
    rows.append({"check": "semantic_sets", "passed": ok_sets, "observed": "|".join(sets)})
    if not ok_sets:
        failures.append(f"Expected only people and numbers sets; observed {sets}")

    if "graph_description_order" in data:
        orders = sorted(data["graph_description_order"].dropna().astype(str).unique().tolist())
        ok = orders == ["sorted_nodes_sorted_edges"]
        rows.append({"check": "graph_description_order", "passed": ok, "observed": "|".join(orders)})
        if not ok:
            failures.append(f"Expected sorted_nodes_sorted_edges only; observed {orders}")
    else:
        rows.append({"check": "graph_description_order", "passed": False, "observed": "missing_column"})
        failures.append("Missing graph_description_order column")

    if "graph_naming" in data:
        people_naming = sorted(data.loc[data["set"].eq("people"), "graph_naming"].dropna().astype(str).unique().tolist())
        number_naming = sorted(data.loc[data["set"].eq("numbers"), "graph_naming"].dropna().astype(str).unique().tolist())
        ok_people = people_naming == ["names_naming"]
        ok_numbers = number_naming == ["random_naming"]
        rows.append({"check": "people_graph_naming", "passed": ok_people, "observed": "|".join(people_naming)})
        rows.append({"check": "numbers_graph_naming", "passed": ok_numbers, "observed": "|".join(number_naming)})
        if not ok_people:
            failures.append(f"Expected people=names_naming only; observed {people_naming}")
        if not ok_numbers:
            failures.append(f"Expected numbers=random_naming only; observed {number_naming}")
    else:
        rows.append({"check": "graph_naming", "passed": False, "observed": "missing_column"})
        failures.append("Missing graph_naming column")

    if "analysis_condition" in data:
        condition_sets = (
            data[["analysis_condition", "set"]]
            .drop_duplicates()
            .groupby("analysis_condition")["set"]
            .nunique()
        )
        unmatched = int((condition_sets != 2).sum())
        ok = unmatched == 0 and len(condition_sets) > 0
        rows.append({
            "check": "paired_analysis_conditions",
            "passed": ok,
            "observed": f"conditions={len(condition_sets)};unmatched={unmatched}",
        })
        if not ok:
            failures.append(f"Found {unmatched} analysis conditions without both semantic sets")
    else:
        rows.append({"check": "paired_analysis_conditions", "passed": False, "observed": "missing_column"})
        failures.append("Missing analysis_condition column")

    return pd.DataFrame(rows), failures


def _candidate_audit(data: pd.DataFrame, candidates: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        values = pd.to_numeric(data[candidate], errors="coerce")
        item_nunique = data.assign(_v=values).groupby("item_key")["_v"].nunique(dropna=True)
        rows.append({
            "candidate": candidate,
            "coverage": float(values.notna().mean()),
            "unique_values": int(values.nunique(dropna=True)),
            "standard_deviation": float(values.std(ddof=0)),
            "max_unique_values_within_item": int(item_nunique.max()) if len(item_nunique) else 0,
            "is_item_level": bool((item_nunique <= 1).all()),
        })
    return pd.DataFrame(rows)


def _permute_item_vectors_within_set(
    data: pd.DataFrame,
    candidates: Sequence[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Permute complete candidate vectors across items, separately by set.

    This preserves the joint correlation structure among representation variables,
    the people/number item counts, and every behavioural/control column.
    """
    frame = data.copy()
    item_values = (
        frame[["set", "item_key", *candidates]]
        .groupby(["set", "item_key"], as_index=False)
        .first()
    )
    assignment_rows: list[dict[str, object]] = []
    replacement_parts: list[pd.DataFrame] = []
    rng = np.random.default_rng(seed)
    for semantic_set, group in item_values.groupby("set", sort=True):
        group = group.sort_values("item_key").reset_index(drop=True)
        donor_order = rng.permutation(len(group))
        donor = group.iloc[donor_order].reset_index(drop=True)
        replacement = pd.DataFrame({
            "set": group["set"],
            "item_key": group["item_key"],
        })
        for candidate in candidates:
            replacement[candidate] = donor[candidate].to_numpy()
        replacement_parts.append(replacement)
        for recipient, source_item in zip(group["item_key"], donor["item_key"]):
            assignment_rows.append({
                "set": semantic_set,
                "recipient_item": recipient,
                "donor_item": source_item,
            })
    replacement = pd.concat(replacement_parts, ignore_index=True)
    frame = frame.drop(columns=list(candidates)).merge(
        replacement,
        on=["set", "item_key"],
        how="left",
        validate="many_to_one",
    )
    frame = _materialise_interactions(frame, candidates)
    return frame, pd.DataFrame(assignment_rows)


def _extract_numeric_coefficients(
    pipe,
    columns: Sequence[str],
    *,
    repeat_seed: int,
    fold: int,
    model: str,
    active_threshold: float,
) -> list[dict[str, object]]:
    names = pipe.named_steps["features"].get_feature_names_out()
    coefficients = pipe.named_steps["model"].coef_[0]
    mapping = {str(name): float(coef) for name, coef in zip(names, coefficients)}
    rows: list[dict[str, object]] = []
    for column in columns:
        coefficient = mapping.get(f"numeric__{column}", 0.0)
        rows.append({
            "repeat_seed": repeat_seed,
            "fold": fold,
            "model": model,
            "term": column,
            "base_candidate": column.removesuffix("__x_people"),
            "term_type": "set_interaction" if column.endswith("__x_people") else "main_effect",
            "standardised_coefficient": coefficient,
            "selected_nonzero": abs(coefficient) > 1e-8,
            "selected_active": abs(coefficient) >= active_threshold,
            "sign": int(np.sign(coefficient)),
        })
    return rows


def _fit_one_outer_fold(
    data: pd.DataFrame,
    *,
    repeat_seed: int,
    fold: int,
    train_items: Sequence[str],
    test_items: Sequence[str],
    requested_candidates: Sequence[str],
    min_fold_coverage: float,
    Cs: Sequence[float],
    l1_ratios: Sequence[float],
    inner_item_folds: int,
    active_threshold: float,
) -> dict[str, list[dict[str, object]]]:
    train = data[data["item_key"].isin(train_items)].copy()
    test = data[data["item_key"].isin(test_items)].copy()
    if train.empty or test.empty or train[OUTCOME].nunique() < 2:
        return {"errors": [{
            "repeat_seed": repeat_seed,
            "fold": fold,
            "status": "invalid_outer_fold",
            "train_rows": len(train),
            "test_rows": len(test),
        }]}

    candidates, fold_audit = _eligible_in_training(
        train, requested_candidates, min_fold_coverage
    )
    if not candidates:
        return {"errors": [{
            "repeat_seed": repeat_seed,
            "fold": fold,
            "status": "no_eligible_candidates",
        }]}

    interaction_columns = [_interaction_name(column) for column in candidates]
    numeric_controls = _numeric_controls(train)
    categorical_controls = _categorical_controls(train, pooled=True)

    common_hp, common_tuning = _tune(
        train,
        numeric_controls,
        categorical_controls,
        candidates,
        Cs,
        l1_ratios,
        inner_item_folds,
        repeat_seed + fold * 101,
        baseline=False,
    )
    interaction_hp, interaction_tuning = _tune(
        train,
        numeric_controls,
        categorical_controls,
        [*candidates, *interaction_columns],
        Cs,
        l1_ratios,
        inner_item_folds,
        repeat_seed + fold * 101 + 17,
        baseline=False,
    )

    base_predictors = [*numeric_controls, *categorical_controls]
    common_predictors = [*numeric_controls, *candidates, *categorical_controls]
    interaction_predictors = [
        *numeric_controls,
        *candidates,
        *interaction_columns,
        *categorical_controls,
    ]

    models = {
        "baseline_common_matched": (
            _pipeline(
                numeric_controls,
                categorical_controls,
                C=common_hp.C,
                l1_ratio=common_hp.l1_ratio,
                random_state=repeat_seed + fold * 1000 + 1,
            ),
            base_predictors,
        ),
        "common_tuned": (
            _pipeline(
                [*numeric_controls, *candidates],
                categorical_controls,
                C=common_hp.C,
                l1_ratio=common_hp.l1_ratio,
                random_state=repeat_seed + fold * 1000 + 2,
            ),
            common_predictors,
        ),
        "baseline_interaction_matched": (
            _pipeline(
                numeric_controls,
                categorical_controls,
                C=interaction_hp.C,
                l1_ratio=interaction_hp.l1_ratio,
                random_state=repeat_seed + fold * 1000 + 3,
            ),
            base_predictors,
        ),
        "common_interaction_matched": (
            _pipeline(
                [*numeric_controls, *candidates],
                categorical_controls,
                C=interaction_hp.C,
                l1_ratio=interaction_hp.l1_ratio,
                random_state=repeat_seed + fold * 1000 + 4,
            ),
            common_predictors,
        ),
        "interaction_tuned": (
            _pipeline(
                [*numeric_controls, *candidates, *interaction_columns],
                categorical_controls,
                C=interaction_hp.C,
                l1_ratio=interaction_hp.l1_ratio,
                random_state=repeat_seed + fold * 1000 + 5,
            ),
            interaction_predictors,
        ),
    }

    y_train = train[OUTCOME].astype(int).to_numpy()
    train_weight = _item_equal_weights(train)
    fitted = {}
    try:
        for model_name, (pipe, predictors) in models.items():
            fitted[model_name] = _fit_pipeline(
                pipe,
                train[predictors],
                y_train,
                train_weight,
            )
    except Exception as exc:
        return {"errors": [{
            "repeat_seed": repeat_seed,
            "fold": fold,
            "status": f"fit_error:{type(exc).__name__}",
            "error": str(exc),
        }]}

    probabilities: dict[str, np.ndarray] = {}
    for model_name, (_, predictors) in models.items():
        probabilities[model_name] = fitted[model_name].predict_proba(test[predictors])[:, 1]

    test_weight = _item_equal_weights(test)
    prediction_rows: list[dict[str, object]] = []
    for position, (_, row) in enumerate(test.iterrows()):
        output = {
            "repeat_seed": repeat_seed,
            "fold": fold,
            "source_row_id": int(row["source_row_id"]),
            "set": row["set"],
            "item_key": row["item_key"],
            "outcome": int(row[OUTCOME]),
            "weight": float(test_weight[position]),
        }
        for model_name in PREDICTION_COLUMNS:
            output[f"prediction_{model_name}"] = float(probabilities[model_name][position])
        prediction_rows.append(output)

    coefficient_rows = []
    coefficient_rows.extend(_extract_numeric_coefficients(
        fitted["common_tuned"],
        candidates,
        repeat_seed=repeat_seed,
        fold=fold,
        model="common_tuned",
        active_threshold=active_threshold,
    ))
    coefficient_rows.extend(_extract_numeric_coefficients(
        fitted["interaction_tuned"],
        [*candidates, *interaction_columns],
        repeat_seed=repeat_seed,
        fold=fold,
        model="interaction_tuned",
        active_threshold=active_threshold,
    ))
    eligible = set(candidates)
    for candidate in requested_candidates:
        if candidate in eligible:
            continue
        for model, terms in (
            ("common_tuned", [candidate]),
            ("interaction_tuned", [candidate, _interaction_name(candidate)]),
        ):
            for term in terms:
                coefficient_rows.append({
                    "repeat_seed": repeat_seed,
                    "fold": fold,
                    "model": model,
                    "term": term,
                    "base_candidate": candidate,
                    "term_type": "set_interaction" if term.endswith("__x_people") else "main_effect",
                    "standardised_coefficient": 0.0,
                    "selected_nonzero": False,
                    "selected_active": False,
                    "sign": 0,
                })

    tuning_rows: list[dict[str, object]] = []
    for model_name, hp, table in (
        ("common_tuned", common_hp, common_tuning),
        ("interaction_tuned", interaction_hp, interaction_tuning),
    ):
        for _, row in table.iterrows():
            ratio = row["l1_ratio"]
            chosen = math.isclose(float(row["C"]), hp.C) and (
                (hp.l1_ratio is None and pd.isna(ratio))
                or (hp.l1_ratio is not None and not pd.isna(ratio) and math.isclose(float(ratio), hp.l1_ratio))
            )
            tuning_rows.append({
                "repeat_seed": repeat_seed,
                "fold": fold,
                "model": model_name,
                "chosen": bool(chosen),
                **row.to_dict(),
            })

    audit_rows = [{
        "repeat_seed": repeat_seed,
        "fold": fold,
        **row,
    } for row in fold_audit]

    return {
        "predictions": prediction_rows,
        "coefficients": coefficient_rows,
        "tuning": tuning_rows,
        "fold_feature_audit": audit_rows,
        "folds": [{
            "repeat_seed": repeat_seed,
            "fold": fold,
            "train_items": int(train["item_key"].nunique()),
            "test_items": int(test["item_key"].nunique()),
            "train_people_items": int(train.loc[train["set"].eq("people"), "item_key"].nunique()),
            "train_number_items": int(train.loc[train["set"].eq("numbers"), "item_key"].nunique()),
            "test_people_items": int(test.loc[test["set"].eq("people"), "item_key"].nunique()),
            "test_number_items": int(test.loc[test["set"].eq("numbers"), "item_key"].nunique()),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "retained_candidates": len(candidates),
            "common_C": common_hp.C,
            "common_l1_ratio": common_hp.l1_ratio,
            "interaction_C": interaction_hp.C,
            "interaction_l1_ratio": interaction_hp.l1_ratio,
            "status": "ok",
        }],
    }


def _evaluate_repeat_frame(
    data: pd.DataFrame,
    *,
    repeat_seed: int,
    pooled_item_folds: int,
    candidates: Sequence[str],
    min_fold_coverage: float,
    Cs: Sequence[float],
    l1_ratios: Sequence[float],
    inner_item_folds: int,
    active_threshold: float,
) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {
        "predictions": [],
        "coefficients": [],
        "tuning": [],
        "fold_feature_audit": [],
        "folds": [],
        "errors": [],
    }
    splits = _outer_splits(data, "pooled", pooled_item_folds, repeat_seed)
    for fold, (train_items, test_items) in enumerate(splits):
        fold_result = _fit_one_outer_fold(
            data,
            repeat_seed=repeat_seed,
            fold=fold,
            train_items=train_items,
            test_items=test_items,
            requested_candidates=candidates,
            min_fold_coverage=min_fold_coverage,
            Cs=Cs,
            l1_ratios=l1_ratios,
            inner_item_folds=inner_item_folds,
            active_threshold=active_threshold,
        )
        for key, rows in fold_result.items():
            result.setdefault(key, []).extend(rows)
    return result


def _repeat_worker(payload: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    candidates = list(payload["candidates"])
    data = _load_source(Path(str(payload["source"])), candidates)
    return _evaluate_repeat_frame(
        data,
        repeat_seed=int(payload["repeat_seed"]),
        pooled_item_folds=int(payload["pooled_item_folds"]),
        candidates=candidates,
        min_fold_coverage=float(payload["min_fold_coverage"]),
        Cs=list(payload["Cs"]),
        l1_ratios=list(payload["l1_ratios"]),
        inner_item_folds=int(payload["inner_item_folds"]),
        active_threshold=float(payload["active_threshold"]),
    )


def _metrics_by_repeat(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for repeat_seed, repeat_group in predictions.groupby("repeat_seed"):
        for subset in ("pooled", "people", "numbers"):
            group = repeat_group if subset == "pooled" else repeat_group[repeat_group["set"].eq(subset)]
            if group.empty:
                continue
            y = group["outcome"].to_numpy(dtype=int)
            w = group["weight"].to_numpy(dtype=float)
            model_metrics: dict[str, dict[str, float]] = {}
            for model_name in PREDICTION_COLUMNS:
                model_metrics[model_name] = _weighted_metrics(
                    y,
                    group[f"prediction_{model_name}"].to_numpy(dtype=float),
                    w,
                )
            for comparison, (new_model, reference_model) in COMPARISONS.items():
                row = {
                    "repeat_seed": int(repeat_seed),
                    "subset": subset,
                    "comparison": comparison,
                    "new_model": new_model,
                    "reference_model": reference_model,
                    "items": int(group["item_key"].nunique()),
                    "rows": int(len(group)),
                }
                for metric in ("log_loss", "brier_score", "accuracy", "roc_auc"):
                    new_value = model_metrics[new_model][metric]
                    reference_value = model_metrics[reference_model][metric]
                    row[f"new_{metric}"] = new_value
                    row[f"reference_{metric}"] = reference_value
                    row[f"delta_{metric}"] = (
                        new_value - reference_value
                        if np.isfinite(new_value) and np.isfinite(reference_value)
                        else np.nan
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def _summarise_repeat_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (subset, comparison), group in metrics.groupby(["subset", "comparison"]):
        row: dict[str, object] = {
            "subset": subset,
            "comparison": comparison,
            "repeats": int(group["repeat_seed"].nunique()),
        }
        for metric in ("log_loss", "brier_score", "accuracy", "roc_auc"):
            values = pd.to_numeric(group[f"delta_{metric}"], errors="coerce").dropna().to_numpy()
            if not len(values):
                continue
            favourable = values < 0 if metric in ("log_loss", "brier_score") else values > 0
            row.update({
                f"median_delta_{metric}": float(np.median(values)),
                f"mean_delta_{metric}": float(np.mean(values)),
                f"q025_delta_{metric}": float(np.quantile(values, 0.025)),
                f"q975_delta_{metric}": float(np.quantile(values, 0.975)),
                f"fraction_repeats_favourable_{metric}": float(np.mean(favourable)),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def _summarise_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    grouped = coefficients.groupby(["model", "term", "base_candidate", "term_type"])
    for keys, group in grouped:
        values = group["standardised_coefficient"].to_numpy(dtype=float)
        active = group["selected_active"].astype(bool).to_numpy()
        nonzero_values = values[np.abs(values) > 1e-8]
        rows.append({
            "model": keys[0],
            "term": keys[1],
            "base_candidate": keys[2],
            "term_type": keys[3],
            "outer_fits": int(len(group)),
            "active_frequency": float(np.mean(active)),
            "nonzero_frequency": float(np.mean(np.abs(values) > 1e-8)),
            "median_standardised_coefficient": float(np.median(values)),
            "q025_standardised_coefficient": float(np.quantile(values, 0.025)),
            "q975_standardised_coefficient": float(np.quantile(values, 0.975)),
            "fraction_positive": float(np.mean(values > 0)),
            "fraction_negative": float(np.mean(values < 0)),
            "sign_consistency_among_nonzero": (
                float(max(np.mean(nonzero_values > 0), np.mean(nonzero_values < 0)))
                if len(nonzero_values) else np.nan
            ),
        })
    return pd.DataFrame(rows)


def _average_repeated_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    aggregation = {
        "set": "first",
        "item_key": "first",
        "outcome": "first",
    }
    for model_name in PREDICTION_COLUMNS:
        aggregation[f"prediction_{model_name}"] = "mean"
    averaged = predictions.groupby("source_row_id", as_index=False).agg(aggregation)
    counts = averaged.groupby("item_key")["item_key"].transform("size").to_numpy(dtype=float)
    averaged["weight"] = 1.0 / np.maximum(counts, 1.0)
    return averaged


def _bootstrap_once(
    averaged: pd.DataFrame,
    people_items: np.ndarray,
    number_items: np.ndarray,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    sampled = [
        *rng.choice(people_items, size=len(people_items), replace=True).tolist(),
        *rng.choice(number_items, size=len(number_items), replace=True).tolist(),
    ]
    parts: list[pd.DataFrame] = []
    for draw_index, item in enumerate(sampled):
        part = averaged[averaged["item_key"].eq(item)].copy()
        part["bootstrap_item_copy"] = draw_index
        part["bootstrap_weight"] = 1.0 / max(len(part), 1)
        parts.append(part)
    sample = pd.concat(parts, ignore_index=True)
    y = sample["outcome"].to_numpy(dtype=int)
    w = sample["bootstrap_weight"].to_numpy(dtype=float)
    model_metrics = {
        model_name: _weighted_metrics(
            y,
            sample[f"prediction_{model_name}"].to_numpy(dtype=float),
            w,
        )
        for model_name in PREDICTION_COLUMNS
    }
    rows: list[dict[str, object]] = []
    for comparison, (new_model, reference_model) in COMPARISONS.items():
        row = {"comparison": comparison}
        for metric in ("log_loss", "brier_score", "accuracy", "roc_auc"):
            new_value = model_metrics[new_model][metric]
            ref_value = model_metrics[reference_model][metric]
            row[f"delta_{metric}"] = (
                new_value - ref_value
                if np.isfinite(new_value) and np.isfinite(ref_value)
                else np.nan
            )
        rows.append(row)
    return rows


def _run_bootstrap(
    predictions: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if repetitions <= 0:
        return pd.DataFrame(), pd.DataFrame()
    averaged = _average_repeated_predictions(predictions)
    people_items = averaged.loc[averaged["set"].eq("people"), "item_key"].unique()
    number_items = averaged.loc[averaged["set"].eq("numbers"), "item_key"].unique()
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for replicate in range(repetitions):
        for row in _bootstrap_once(averaged, people_items, number_items, rng):
            rows.append({"replicate": replicate, **row})
    replicates = pd.DataFrame(rows)
    summary_rows: list[dict[str, object]] = []
    for comparison, group in replicates.groupby("comparison"):
        row: dict[str, object] = {"comparison": comparison, "bootstrap_repetitions": repetitions}
        for metric in ("log_loss", "brier_score", "accuracy", "roc_auc"):
            values = group[f"delta_{metric}"].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            favourable = values < 0 if metric in ("log_loss", "brier_score") else values > 0
            row.update({
                f"median_delta_{metric}": float(np.median(values)),
                f"q025_delta_{metric}": float(np.quantile(values, 0.025)),
                f"q975_delta_{metric}": float(np.quantile(values, 0.975)),
                f"fraction_favourable_{metric}": float(np.mean(favourable)),
            })
        summary_rows.append(row)
    return replicates, pd.DataFrame(summary_rows)


def _permutation_worker(payload: dict[str, object]) -> dict[str, object]:
    candidates = list(payload["candidates"])
    data = _load_source(Path(str(payload["source"])), candidates)
    permutation_id = int(payload["permutation_id"])
    permutation_seed = int(payload["permutation_seed"])
    permuted, assignments = _permute_item_vectors_within_set(
        data,
        candidates,
        permutation_seed,
    )
    prediction_rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    for repeat_seed in payload["repeat_seeds"]:
        result = _evaluate_repeat_frame(
            permuted,
            repeat_seed=int(repeat_seed),
            pooled_item_folds=int(payload["pooled_item_folds"]),
            candidates=candidates,
            min_fold_coverage=float(payload["min_fold_coverage"]),
            Cs=list(payload["Cs"]),
            l1_ratios=list(payload["l1_ratios"]),
            inner_item_folds=int(payload["inner_item_folds"]),
            active_threshold=float(payload["active_threshold"]),
        )
        prediction_rows.extend(result.get("predictions", []))
        errors.extend(result.get("errors", []))
    if not prediction_rows:
        return {
            "permutation_id": permutation_id,
            "status": "failed",
            "errors": len(errors),
        }
    metrics = _metrics_by_repeat(pd.DataFrame(prediction_rows))
    pooled = metrics[metrics["subset"].eq("pooled")]
    output: dict[str, object] = {
        "permutation_id": permutation_id,
        "permutation_seed": permutation_seed,
        "status": "ok",
        "successful_repeats": int(pooled["repeat_seed"].nunique()),
        "assignment_fixed_points": int((assignments["recipient_item"] == assignments["donor_item"]).sum()),
    }
    for comparison in COMPARISONS:
        group = pooled[pooled["comparison"].eq(comparison)]
        for metric in ("log_loss", "brier_score", "accuracy", "roc_auc"):
            values = group[f"delta_{metric}"].dropna().to_numpy(dtype=float)
            output[f"{comparison}__mean_delta_{metric}"] = float(np.mean(values)) if len(values) else np.nan
    return output


def _permutation_tests(
    observed_metrics: pd.DataFrame,
    permutation_statistics: pd.DataFrame,
    repeat_seeds: Sequence[int],
) -> pd.DataFrame:
    observed = observed_metrics[
        observed_metrics["repeat_seed"].isin(repeat_seeds)
        & observed_metrics["subset"].eq("pooled")
    ]
    null = permutation_statistics[permutation_statistics["status"].eq("ok")]
    rows: list[dict[str, object]] = []
    for comparison in COMPARISONS:
        observed_group = observed[observed["comparison"].eq(comparison)]
        for metric in ("log_loss", "brier_score", "accuracy", "roc_auc"):
            observed_values = observed_group[f"delta_{metric}"].dropna().to_numpy(dtype=float)
            column = f"{comparison}__mean_delta_{metric}"
            null_values = pd.to_numeric(null.get(column), errors="coerce").dropna().to_numpy(dtype=float)
            if not len(observed_values) or not len(null_values):
                continue
            observed_stat = float(np.mean(observed_values))
            if metric in ("log_loss", "brier_score"):
                extreme = null_values <= observed_stat
                alternative = "more_negative_is_better"
            else:
                extreme = null_values >= observed_stat
                alternative = "more_positive_is_better"
            rows.append({
                "comparison": comparison,
                "metric": metric,
                "observed_mean_delta": observed_stat,
                "null_repetitions": int(len(null_values)),
                "null_mean": float(np.mean(null_values)),
                "null_sd": float(np.std(null_values, ddof=1)) if len(null_values) > 1 else np.nan,
                "null_q025": float(np.quantile(null_values, 0.025)),
                "null_q975": float(np.quantile(null_values, 0.975)),
                "permutation_p_value": float((1 + np.sum(extreme)) / (1 + len(null_values))),
                "alternative": alternative,
            })
    return pd.DataFrame(rows)


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    """Atomically replace a CSV so an interrupted write cannot corrupt the checkpoint."""
    if frame is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _merge_permutation_checkpoint(
    existing: pd.DataFrame,
    result: dict[str, object],
    path: Path,
) -> pd.DataFrame:
    """Merge one completed permutation and atomically checkpoint it."""
    new = pd.DataFrame([result])
    if existing is not None and not existing.empty:
        merged = pd.concat([existing, new], ignore_index=True)
    else:
        merged = new
    if "permutation_id" in merged.columns:
        merged["permutation_id"] = pd.to_numeric(
            merged["permutation_id"], errors="coerce"
        ).astype("Int64")
        merged = (
            merged.dropna(subset=["permutation_id"])
            .drop_duplicates(["permutation_id"], keep="last")
            .sort_values("permutation_id")
            .reset_index(drop=True)
        )
    _write_table(merged, path)
    return merged


def _collect_permutations_checkpointed(
    payloads: Sequence[dict[str, object]],
    jobs: int,
    existing: pd.DataFrame,
    checkpoint_path: Path,
    checkpoint_every: int = 1,
) -> pd.DataFrame:
    """Run permutations and persist completed IDs incrementally.

    Successful and failed worker results are checkpointed. Resume considers only
    status=ok complete, so failed IDs are retried on the next invocation.
    """
    if not payloads:
        return existing
    checkpoint_every = max(1, int(checkpoint_every))
    workers = (os.cpu_count() or 1) if jobs == -1 else max(1, int(jobs))
    workers = min(workers, len(payloads))
    frame = existing.copy() if existing is not None else pd.DataFrame()
    pending_since_write: list[dict[str, object]] = []

    def commit(result: dict[str, object], force: bool = False) -> None:
        nonlocal frame, pending_since_write
        pending_since_write.append(result)
        if force or len(pending_since_write) >= checkpoint_every:
            for row in pending_since_write:
                frame = _merge_permutation_checkpoint(frame, row, checkpoint_path)
            pending_since_write = []

    if workers == 1:
        try:
            for index, payload in enumerate(payloads, start=1):
                try:
                    result = _permutation_worker(payload)
                except Exception as exc:
                    result = {
                        "permutation_id": int(payload["permutation_id"]),
                        "permutation_seed": int(payload["permutation_seed"]),
                        "status": f"worker_error:{type(exc).__name__}",
                        "error": str(exc),
                    }
                commit(result)
                if index % 5 == 0 or index == len(payloads):
                    print(
                        f"[pooled-permutation] Completed {index}/{len(payloads)}; "
                        f"checkpoint={checkpoint_path}",
                        flush=True,
                    )
        finally:
            if pending_since_write:
                for row in pending_since_write:
                    frame = _merge_permutation_checkpoint(frame, row, checkpoint_path)
                pending_since_write = []
        return frame

    executor = ProcessPoolExecutor(max_workers=workers)
    futures = {executor.submit(_permutation_worker, payload): payload for payload in payloads}
    try:
        for index, future in enumerate(as_completed(futures), start=1):
            payload = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "permutation_id": int(payload["permutation_id"]),
                    "permutation_seed": int(payload["permutation_seed"]),
                    "status": f"worker_error:{type(exc).__name__}",
                    "error": str(exc),
                }
            commit(result)
            if index % 5 == 0 or index == len(payloads):
                ok_count = (
                    int(frame["status"].eq("ok").sum())
                    if not frame.empty and "status" in frame.columns
                    else 0
                )
                print(
                    f"[pooled-permutation] Completed {index}/{len(payloads)} pending; "
                    f"total checkpointed ok={ok_count}; checkpoint={checkpoint_path}",
                    flush=True,
                )
    except KeyboardInterrupt:
        if pending_since_write:
            for row in pending_since_write:
                frame = _merge_permutation_checkpoint(frame, row, checkpoint_path)
            pending_since_write = []
        print(
            f"[pooled-permutation] Interrupted. Completed results are saved in {checkpoint_path}.",
            flush=True,
        )
        for process in getattr(executor, "_processes", {}).values():
            process.terminate()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    finally:
        if pending_since_write:
            for row in pending_since_write:
                frame = _merge_permutation_checkpoint(frame, row, checkpoint_path)
    return frame


def _collect_parallel(
    payloads: Sequence[dict[str, object]],
    worker,
    jobs: int,
    label: str,
) -> list[dict[str, object]]:
    if not payloads:
        return []
    workers = (os.cpu_count() or 1) if jobs == -1 else max(1, int(jobs))
    workers = min(workers, len(payloads))
    results: list[dict[str, object]] = []
    if workers == 1:
        for index, payload in enumerate(payloads, start=1):
            results.append(worker(payload))
            if index % 5 == 0 or index == len(payloads):
                print(f"[{label}] Completed {index}/{len(payloads)}")
        return results
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(worker, payload): payload for payload in payloads}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                results.append(future.result())
            except Exception as exc:
                payload = futures[future]
                results.append({
                    "errors": [{
                        "status": f"worker_error:{type(exc).__name__}",
                        "error": str(exc),
                        "payload": json.dumps(payload, default=str),
                    }]
                })
            if index % 5 == 0 or index == len(payloads):
                print(f"[{label}] Completed {index}/{len(payloads)}")
    return results


def run(args: argparse.Namespace) -> None:
    input_dir = Path(args.multidimensional_dir).expanduser().resolve()
    source = input_dir / "multidimensional_common_sample.csv"
    if not source.exists():
        raise FileNotFoundError(source)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = _parse_candidate_list(args.candidates)
    data = _load_source(source, candidates)
    restriction_audit, restriction_failures = _input_restriction_audit(data)
    _write_table(restriction_audit, output_dir / "pooled_input_restriction_audit.csv")
    if restriction_failures and not args.allow_unverified_input:
        raise ValueError(
            "Input does not satisfy the strict paired sorted-only naming restrictions: "
            + "; ".join(restriction_failures)
            + ". Use --allow-unverified-input only for synthetic tests or an intentional alternative sample."
        )
    audit = _candidate_audit(data, candidates)
    if not audit["is_item_level"].all():
        bad = audit.loc[~audit["is_item_level"], "candidate"].tolist()
        raise ValueError(
            "The pooled interaction analysis requires item-level candidates. "
            f"Non-item-level variables: {bad}"
        )
    _write_table(audit, output_dir / "pooled_candidate_audit.csv")

    repeat_seeds = [int(args.seed) + index for index in range(int(args.repeats))]
    repeated_predictions_path = output_dir / "pooled_repeated_predictions.csv"
    repeated_metrics_path = output_dir / "pooled_repeated_metrics.csv"

    if args.resume and repeated_predictions_path.exists():
        predictions = pd.read_csv(repeated_predictions_path, low_memory=False)
        completed_seeds = set(pd.to_numeric(predictions["repeat_seed"], errors="coerce").dropna().astype(int))
    else:
        predictions = pd.DataFrame()
        completed_seeds = set()

    pending_seeds = [seed for seed in repeat_seeds if seed not in completed_seeds]
    payloads = [{
        "source": str(source),
        "repeat_seed": repeat_seed,
        "pooled_item_folds": args.pooled_item_folds,
        "candidates": candidates,
        "min_fold_coverage": args.min_fold_coverage,
        "Cs": args.Cs,
        "l1_ratios": args.l1_ratios,
        "inner_item_folds": args.inner_item_folds,
        "active_threshold": args.active_coefficient_threshold,
    } for repeat_seed in pending_seeds]

    print("[pooled-interaction] Design:")
    print({
        "candidates": candidates,
        "repeats": args.repeats,
        "pending_repeats": len(pending_seeds),
        "pooled_item_folds": args.pooled_item_folds,
        "inner_item_folds": args.inner_item_folds,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "permutations": args.permutations,
        "permutation_repeats": args.permutation_repeats,
    })

    repeat_results = _collect_parallel(payloads, _repeat_worker, args.jobs, "pooled-interaction")
    tables: dict[str, list[dict[str, object]]] = {
        "predictions": [], "coefficients": [], "tuning": [],
        "fold_feature_audit": [], "folds": [], "errors": [],
    }
    for result in repeat_results:
        for key in tables:
            tables[key].extend(result.get(key, []))

    new_predictions = pd.DataFrame(tables["predictions"])
    if not predictions.empty and not new_predictions.empty:
        predictions = pd.concat([predictions, new_predictions], ignore_index=True)
    elif predictions.empty:
        predictions = new_predictions
    if predictions.empty:
        raise RuntimeError("No successful repeated-CV predictions were produced.")
    predictions = predictions.drop_duplicates(
        ["repeat_seed", "source_row_id"], keep="last"
    ).sort_values(["repeat_seed", "source_row_id"])
    _write_table(predictions, repeated_predictions_path)

    for key, filename in (
        ("coefficients", "pooled_coefficients.csv"),
        ("tuning", "pooled_tuning.csv"),
        ("fold_feature_audit", "pooled_fold_feature_audit.csv"),
        ("folds", "pooled_folds.csv"),
        ("errors", "pooled_errors.csv"),
    ):
        new = pd.DataFrame(tables[key])
        path = output_dir / filename
        if args.resume and path.exists():
            old = pd.read_csv(path, low_memory=False)
            new = pd.concat([old, new], ignore_index=True)
        if not new.empty:
            subset = [column for column in ("repeat_seed", "fold", "model", "term", "column", "status") if column in new]
            if subset:
                new = new.drop_duplicates(subset, keep="last")
            _write_table(new, path)

    metrics = _metrics_by_repeat(predictions)
    metric_summary = _summarise_repeat_metrics(metrics)
    _write_table(metrics, repeated_metrics_path)
    _write_table(metric_summary, output_dir / "pooled_repeated_summary.csv")

    coefficients_path = output_dir / "pooled_coefficients.csv"
    if coefficients_path.exists():
        coefficient_summary = _summarise_coefficients(pd.read_csv(coefficients_path, low_memory=False))
        _write_table(coefficient_summary, output_dir / "pooled_coefficient_stability.csv")

    bootstrap_replicates, bootstrap_summary = _run_bootstrap(
        predictions,
        int(args.bootstrap_repetitions),
        int(args.seed) + 700001,
    )
    _write_table(bootstrap_replicates, output_dir / "pooled_bootstrap_replicates.csv")
    _write_table(bootstrap_summary, output_dir / "pooled_bootstrap_summary.csv")

    permutation_statistics_path = output_dir / "pooled_permutation_statistics.csv"
    if args.resume and permutation_statistics_path.exists():
        permutation_statistics = pd.read_csv(permutation_statistics_path, low_memory=False)
        completed_permutations = set(
            pd.to_numeric(
                permutation_statistics.loc[permutation_statistics["status"].eq("ok"), "permutation_id"],
                errors="coerce",
            ).dropna().astype(int)
        )
    else:
        permutation_statistics = pd.DataFrame()
        completed_permutations = set()

    permutation_repeat_count = min(int(args.permutation_repeats), len(repeat_seeds))
    permutation_repeat_seeds = repeat_seeds[:permutation_repeat_count]
    pending_permutations = [
        permutation_id for permutation_id in range(int(args.permutations))
        if permutation_id not in completed_permutations
    ]
    permutation_payloads = [{
        "source": str(source),
        "permutation_id": permutation_id,
        "permutation_seed": int(args.seed) + 1000003 + permutation_id,
        "repeat_seeds": permutation_repeat_seeds,
        "pooled_item_folds": args.pooled_item_folds,
        "candidates": candidates,
        "min_fold_coverage": args.min_fold_coverage,
        "Cs": args.Cs,
        "l1_ratios": args.l1_ratios,
        "inner_item_folds": args.inner_item_folds,
        "active_threshold": args.active_coefficient_threshold,
    } for permutation_id in pending_permutations]

    if permutation_payloads:
        print(
            "[pooled-permutation] Resumable mode: completed permutation IDs are "
            f"atomically checkpointed every {args.permutation_checkpoint_every} result(s).",
            flush=True,
        )
        permutation_statistics = _collect_permutations_checkpointed(
            permutation_payloads,
            args.jobs,
            permutation_statistics,
            permutation_statistics_path,
            checkpoint_every=args.permutation_checkpoint_every,
        )

    if not permutation_statistics.empty:
        tests = _permutation_tests(metrics, permutation_statistics, permutation_repeat_seeds)
        _write_table(tests, output_dir / "pooled_permutation_tests.csv")
    else:
        tests = pd.DataFrame()

    metadata = {
        "source": str(source),
        "candidates": candidates,
        "candidate_role": "all candidates enter at the same level; task spread is not forced",
        "models": {
            "baseline_common_matched": "controls only, same hyperparameters as common model",
            "common_tuned": "candidate main effects with shared people/number slopes",
            "baseline_interaction_matched": "controls only, same hyperparameters as interaction model",
            "common_interaction_matched": "candidate main effects, same hyperparameters as interaction model",
            "interaction_tuned": "candidate main effects plus candidate x people interactions",
        },
        "primary_comparison": "interaction_minus_common",
        "primary_metric": "log_loss",
        "repeats": int(args.repeats),
        "repeat_seeds": repeat_seeds,
        "outer_folds": int(args.pooled_item_folds),
        "inner_folds": int(args.inner_item_folds),
        "Cs": list(args.Cs),
        "l1_ratios": list(args.l1_ratios),
        "bootstrap_repetitions": int(args.bootstrap_repetitions),
        "permutations_requested": int(args.permutations),
        "permutation_repeat_seeds": permutation_repeat_seeds,
        "permutation_checkpoint_every": int(args.permutation_checkpoint_every),
        "permutation_checkpoint_path": str(permutation_statistics_path),
        "permutation_note": (
            "Each permutation shuffles the complete candidate vector across items within semantic set "
            "and reruns nested tuning for the listed permutation repeat seeds."
        ),
        "input_restrictions": (
            "Inherited from the v11.2 sorted external common sample: paired shared conditions, "
            "sorted_nodes_sorted_edges only, people=names_naming, numbers=random_naming."
        ),
    }
    (output_dir / "pooled_interaction_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("[pooled-interaction] Repeated-CV summary:")
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(metric_summary.to_string(index=False))
    if not bootstrap_summary.empty:
        print("[pooled-interaction] Stratified item-bootstrap summary:")
        with pd.option_context("display.max_columns", None, "display.width", 220):
            print(bootstrap_summary.to_string(index=False))
    if not tests.empty:
        print("[pooled-interaction] Within-set vector-permutation tests:")
        with pd.option_context("display.max_columns", None, "display.width", 220):
            print(tests.to_string(index=False))
    print(f"[pooled-interaction] Results written to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Repeated nested item-held-out pooled comparison of controls-only, common-slope, "
            "and set-interaction representation models, with stratified item bootstrap and "
            "within-set feature-vector permutation inference."
        )
    )
    parser.add_argument("--multidimensional-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidates", nargs="*", default=list(DEFAULT_CANDIDATES))
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--pooled-item-folds", type=int, default=7)
    parser.add_argument("--inner-item-folds", type=int, default=5)
    parser.add_argument("--Cs", type=_parse_float_list, default=_parse_float_list("0.03,0.1,0.3,1,3"))
    parser.add_argument("--l1-ratios", type=_parse_float_list, default=_parse_float_list("0.1,0.5,0.9"))
    parser.add_argument("--min-fold-coverage", type=float, default=0.80)
    parser.add_argument("--active-coefficient-threshold", type=float, default=0.02)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=0)
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=5,
        help=(
            "Number of repeated outer-CV seeds rerun inside every permutation. The observed "
            "statistic is recomputed on exactly these seeds."
        ),
    )
    parser.add_argument(
        "--permutation-checkpoint-every",
        type=int,
        default=1,
        help=(
            "Atomically checkpoint after this many completed permutations. "
            "The default of 1 maximises interruption safety."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-unverified-input",
        action="store_true",
        help="Bypass strict checks for paired conditions, sorted-only ordering, and required naming schemes.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.permutation_repeats < 1:
        raise ValueError("--permutation-repeats must be at least 1")
    if args.permutation_checkpoint_every < 1:
        raise ValueError("--permutation-checkpoint-every must be at least 1")
    if args.bootstrap_repetitions < 0 or args.permutations < 0:
        raise ValueError("Bootstrap repetitions and permutations cannot be negative.")
    run(args)


if __name__ == "__main__":
    main()
