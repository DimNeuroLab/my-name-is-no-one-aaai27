from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


OUTCOME = "planning_decision_correct"

# Structural/task-state controls remain in every model. Representation, prompt,
# context and path-history dimensions compete only with one another.
DEFAULT_NUMERIC_CONTROLS = (
    "z_origin_degree",
    "z_origin_is_reward",
    "z_decision_index",
    "z_total_rewards",
    "z_prior_path_nodes",
)
DEFAULT_CATEGORICAL_CONTROLS = (
    "graph_key",
    "analysis_condition",
)

# Variables excluded because they are identifiers, deterministic transforms, or
# unsuitable as competing scientific predictors.
EXCLUDED_EXACT = {
    "z_spread_gap",  # deterministic combination of generic and task spread
    "z_generic_minus_task_spread",
}
EXCLUDED_SUBSTRINGS = (
    "canonical_item",
    "n_contexts",
    "context_count",
    "theme_entropy_raw",
    "effective_themes",
)

DYNAMIC_PATH_MARKERS = (
    "prior_path_repetition",
    "prior_focal_visits",
    "prior_unrelated_path",
)


@dataclass(frozen=True)
class OuterTask:
    subset: str
    scope: str
    fold: int
    train_items: tuple[str, ...]
    test_items: tuple[str, ...]


@dataclass(frozen=True)
class HyperParameters:
    C: float
    l1_ratio: float | None


def _stable_hash(text: str, seed: int) -> int:
    payload = f"{seed}::{text}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def _normalise_item(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    if isinstance(value, (int, float, np.integer, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _make_onehot() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _safe_auc(y: np.ndarray, p: np.ndarray, weight: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    try:
        return float(roc_auc_score(y, p, sample_weight=weight))
    except ValueError:
        return np.nan


def _weighted_metrics(y: np.ndarray, p: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    y = np.asarray(y, dtype=int)
    weight = np.asarray(weight, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {
        "log_loss": float(log_loss(y, p, sample_weight=weight, labels=[0, 1])),
        "brier_score": float(np.average((y - p) ** 2, weights=weight)),
        "accuracy": float(accuracy_score(y, pred, sample_weight=weight)),
        "roc_auc": _safe_auc(y, p, weight),
    }


def _item_equal_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("item_key")["item_key"].transform("size").to_numpy(dtype=float)
    return 1.0 / np.maximum(counts, 1.0)


def _family_for(column: str) -> str:
    c = column.lower()
    if c == "z_task_context_spread":
        return "task_context_geometry"
    if c == "z_generic_spread":
        return "generic_context_geometry"
    if "shift_x_generic_spread" in c:
        return "geometry_interactions"
    if any(token in c for token in ("energy_distance", "centroid_shift", "relative_shift")):
        return "cross_domain_displacement"
    if any(token in c for token in ("knn_mixing", "connectedness", "hubness", "isolation")):
        return "neighbourhood_geometry"
    if "theme_entropy" in c:
        return "thematic_diversity"
    if "context_spread" in c:
        return "context_dispersion"
    if any(token in c for token in ("label_char_length", "unique_char_ratio", "edit_similarity")):
        return "surface_form"
    if any(token in c for token in (
        "prompt_occurrence", "prompt_repetition", "first_position", "prior_occurrence",
        "prior_repetition", "repeat_density", "mention_gap", "mention_span",
    )):
        return "prompt_exposure"
    if any(token in c for token in ("unrelated", "distractor")) and "prior_unrelated_path" not in c:
        return "unrelated_context"
    if any(marker in c for marker in DYNAMIC_PATH_MARKERS):
        return "path_history"
    if any(token in c for token in (
        "input_context", "graph_description", "task_description", "estimated_tokens"
    )):
        return "context_length"
    return "other_representation"


def _is_excluded_candidate(column: str) -> tuple[bool, str]:
    if column in EXCLUDED_EXACT:
        return True, "deterministic_redundancy"
    lower = column.lower()
    for marker in EXCLUDED_SUBSTRINGS:
        if marker in lower:
            return True, f"excluded_marker:{marker}"
    if lower.endswith("_isolation"):
        return True, "isolation_redundant_with_connectedness"
    return False, ""


def _materialise_derived(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["set"] = data["set"].astype(str)
    data["item"] = data["item"].map(_normalise_item)
    data["item_key"] = data["set"] + "::" + data["item"]
    if (
        "z_shift_x_generic_spread" not in data
        and {"z_centroid_shift", "z_generic_spread"}.issubset(data.columns)
    ):
        data["z_shift_x_generic_spread"] = (
            pd.to_numeric(data["z_centroid_shift"], errors="coerce")
            * pd.to_numeric(data["z_generic_spread"], errors="coerce")
        )
    return data


def _infer_level(data: pd.DataFrame, column: str) -> tuple[str, int, int]:
    work = data[["item_key", "analysis_condition", column]].copy()
    work[column] = pd.to_numeric(work[column], errors="coerce")
    item_nunique = work.groupby("item_key")[column].nunique(dropna=True)
    max_item_nunique = int(item_nunique.max()) if len(item_nunique) else 0
    condition_nunique = work.groupby(["item_key", "analysis_condition"])[column].nunique(dropna=True)
    max_condition_nunique = int(condition_nunique.max()) if len(condition_nunique) else 0
    if max_item_nunique <= 1:
        level = "item"
    elif max_condition_nunique <= 1:
        level = "item_condition"
    else:
        level = "decision"
    return level, max_item_nunique, max_condition_nunique


def _discover_candidates(data: pd.DataFrame, min_coverage: float) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    controls = set(DEFAULT_NUMERIC_CONTROLS)
    rows: list[dict[str, object]] = []
    retained: list[str] = []
    for column in sorted(c for c in data.columns if c.startswith("z_")):
        if column in controls:
            rows.append({
                "column": column,
                "status": "structural_control",
                "reason": "always_included_control",
                "family": "structural_control",
            })
            continue
        excluded, reason = _is_excluded_candidate(column)
        values = pd.to_numeric(data[column], errors="coerce")
        coverage = float(values.notna().mean())
        unique = int(values.nunique(dropna=True))
        sd = float(values.std(ddof=0)) if values.notna().sum() else np.nan
        level, max_item_nunique, max_condition_nunique = _infer_level(data, column)
        family = _family_for(column)
        if excluded:
            status = "excluded"
        elif coverage < min_coverage:
            status = "low_coverage"
            reason = f"coverage<{min_coverage}"
        elif unique < 2 or not np.isfinite(sd) or sd <= 1e-12:
            status = "constant"
            reason = "no_usable_variation"
        else:
            status = "retained"
            retained.append(column)
        rows.append({
            "column": column,
            "status": status,
            "reason": reason,
            "family": family,
            "level": level,
            "coverage": coverage,
            "unique": unique,
            "sd": sd,
            "max_unique_within_item": max_item_nunique,
            "max_unique_within_item_condition": max_condition_nunique,
        })
    audit = pd.DataFrame(rows)
    retained_audit = audit[audit["status"].eq("retained")].copy()
    scopes = {
        "representation_only": retained_audit.loc[
            retained_audit["level"].eq("item"), "column"
        ].tolist(),
        "predecision_all": retained_audit.loc[
            ~retained_audit["family"].eq("path_history"), "column"
        ].tolist(),
        "all_previous_dimensions": retained_audit["column"].tolist(),
    }
    return audit, scopes


def _eligible_in_training(data: pd.DataFrame, columns: Sequence[str], min_coverage: float) -> tuple[list[str], list[dict[str, object]]]:
    retained: list[str] = []
    audit: list[dict[str, object]] = []
    for column in columns:
        values = pd.to_numeric(data[column], errors="coerce") if column in data else pd.Series(dtype=float)
        coverage = float(values.notna().mean()) if len(values) else 0.0
        unique = int(values.nunique(dropna=True)) if len(values) else 0
        sd = float(values.std(ddof=0)) if values.notna().sum() else np.nan
        if coverage < min_coverage:
            status = "low_coverage"
        elif unique < 2 or not np.isfinite(sd) or sd <= 1e-12:
            status = "constant"
        else:
            status = "retained"
            retained.append(column)
        audit.append({
            "column": column,
            "status": status,
            "coverage": coverage,
            "unique": unique,
            "sd": sd,
        })
    return retained, audit


def _numeric_controls(data: pd.DataFrame) -> list[str]:
    result: list[str] = []
    for column in DEFAULT_NUMERIC_CONTROLS:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        if values.notna().mean() >= 0.8 and values.nunique(dropna=True) >= 2:
            result.append(column)
    return result


def _categorical_controls(data: pd.DataFrame, pooled: bool) -> list[str]:
    columns = [column for column in DEFAULT_CATEGORICAL_CONTROLS if column in data]
    if pooled:
        columns = ["set", *columns]
    return columns


def _pipeline(
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    *,
    C: float,
    l1_ratio: float | None,
    random_state: int,
) -> Pipeline:
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_columns:
        transformers.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            list(numeric_columns),
        ))
    if categorical_columns:
        transformers.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", _make_onehot()),
            ]),
            list(categorical_columns),
        ))
    features = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
    if l1_ratio is None:
        model = LogisticRegression(
            penalty="l2",
            solver="liblinear",
            C=float(C),
            max_iter=5000,
            random_state=random_state,
        )
    else:
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=float(C),
            l1_ratio=float(l1_ratio),
            max_iter=10000,
            tol=1e-4,
            n_jobs=1,
            random_state=random_state,
        )
    return Pipeline([("features", features), ("model", model)])


def _fit_pipeline(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, weight: np.ndarray) -> Pipeline:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)
        pipe.fit(X, y, model__sample_weight=weight)
    return pipe


def _inner_item_folds(items: Sequence[str], n_splits: int, seed: int) -> list[tuple[set[str], set[str]]]:
    unique = sorted(set(map(str, items)), key=lambda x: (_stable_hash(x, seed), x))
    n_splits = max(2, min(int(n_splits), len(unique)))
    buckets: list[list[str]] = [[] for _ in range(n_splits)]
    for index, item in enumerate(unique):
        buckets[index % n_splits].append(item)
    all_items = set(unique)
    result: list[tuple[set[str], set[str]]] = []
    for bucket in buckets:
        validation = set(bucket)
        training = all_items - validation
        if training and validation:
            result.append((training, validation))
    return result


def _tune(
    data: pd.DataFrame,
    numeric_controls: Sequence[str],
    categorical_controls: Sequence[str],
    candidates: Sequence[str],
    Cs: Sequence[float],
    l1_ratios: Sequence[float],
    inner_folds: int,
    seed: int,
    baseline: bool,
) -> tuple[HyperParameters, pd.DataFrame]:
    item_folds = _inner_item_folds(data["item_key"].unique(), inner_folds, seed)
    grid: list[HyperParameters]
    if baseline:
        grid = [HyperParameters(C=float(C), l1_ratio=None) for C in Cs]
    else:
        grid = [
            HyperParameters(C=float(C), l1_ratio=float(ratio))
            for C in Cs for ratio in l1_ratios
        ]
    rows: list[dict[str, object]] = []
    predictors = [*numeric_controls, *candidates, *categorical_controls]
    for hp in grid:
        y_all: list[np.ndarray] = []
        p_all: list[np.ndarray] = []
        w_all: list[np.ndarray] = []
        failures = 0
        for fold_index, (train_items, val_items) in enumerate(item_folds):
            train = data[data["item_key"].isin(train_items)].copy()
            val = data[data["item_key"].isin(val_items)].copy()
            if train[OUTCOME].nunique() < 2 or val.empty:
                failures += 1
                continue
            pipe = _pipeline(
                [*numeric_controls, *candidates], categorical_controls,
                C=hp.C, l1_ratio=hp.l1_ratio,
                random_state=seed + fold_index,
            )
            try:
                _fit_pipeline(
                    pipe, train[predictors], train[OUTCOME].astype(int).to_numpy(),
                    _item_equal_weights(train),
                )
                p = pipe.predict_proba(val[predictors])[:, 1]
            except Exception:
                failures += 1
                continue
            y_all.append(val[OUTCOME].astype(int).to_numpy())
            p_all.append(p)
            w_all.append(_item_equal_weights(val))
        if not y_all:
            score = np.inf
            metrics = {"log_loss": np.inf, "brier_score": np.nan, "accuracy": np.nan, "roc_auc": np.nan}
        else:
            y = np.concatenate(y_all)
            p = np.concatenate(p_all)
            w = np.concatenate(w_all)
            metrics = _weighted_metrics(y, p, w)
            score = metrics["log_loss"]
        rows.append({
            "C": hp.C,
            "l1_ratio": hp.l1_ratio,
            "inner_log_loss": score,
            "inner_brier_score": metrics["brier_score"],
            "inner_accuracy": metrics["accuracy"],
            "inner_roc_auc": metrics["roc_auc"],
            "failed_inner_folds": failures,
        })
    tuning = pd.DataFrame(rows)
    valid = tuning[np.isfinite(tuning["inner_log_loss"])].copy()
    if valid.empty:
        raise RuntimeError("All hyperparameter combinations failed during inner item CV.")
    # Deterministic tie-breaking: best log loss, then stronger regularisation,
    # then more ridge-like elastic net.
    valid["l1_tie"] = np.where(valid["l1_ratio"].isna(), -1.0, valid["l1_ratio"].astype(float))
    best = valid.sort_values(
        ["inner_log_loss", "C", "l1_tie"], ascending=[True, True, True]
    ).iloc[0]
    ratio = None if pd.isna(best["l1_ratio"]) else float(best["l1_ratio"])
    return HyperParameters(C=float(best["C"]), l1_ratio=ratio), tuning


def _extract_candidate_coefficients(
    pipe: Pipeline,
    candidates: Sequence[str],
    task: OuterTask,
    active_threshold: float,
) -> list[dict[str, object]]:
    names = pipe.named_steps["features"].get_feature_names_out()
    coefficients = pipe.named_steps["model"].coef_[0]
    mapping = {str(name): float(coef) for name, coef in zip(names, coefficients)}
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        key = f"numeric__{candidate}"
        coefficient = mapping.get(key, 0.0)
        rows.append({
            "subset": task.subset,
            "scope": task.scope,
            "fold": task.fold,
            "candidate": candidate,
            "family": _family_for(candidate),
            "standardised_coefficient": coefficient,
            "selected_nonzero": abs(coefficient) > 1e-8,
            "selected_active": abs(coefficient) >= active_threshold,
            "sign": int(np.sign(coefficient)),
        })
    return rows


def _outer_worker(payload: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    source = Path(str(payload["source"]))
    data = _materialise_derived(pd.read_csv(source, low_memory=False))
    task = OuterTask(
        subset=str(payload["subset"]),
        scope=str(payload["scope"]),
        fold=int(payload["fold"]),
        train_items=tuple(payload["train_items"]),
        test_items=tuple(payload["test_items"]),
    )
    candidates_requested = list(payload["candidates"])
    min_fold_coverage = float(payload["min_fold_coverage"])
    Cs = [float(value) for value in payload["Cs"]]
    l1_ratios = [float(value) for value in payload["l1_ratios"]]
    inner_folds = int(payload["inner_folds"])
    seed = int(payload["seed"])
    active_threshold = float(payload["active_threshold"])

    if task.subset != "pooled":
        data = data[data["set"].eq(task.subset)].copy()
    train = data[data["item_key"].isin(task.train_items)].copy()
    test = data[data["item_key"].isin(task.test_items)].copy()
    if train.empty or test.empty:
        return {"errors": [{
            "subset": task.subset, "scope": task.scope, "fold": task.fold,
            "status": "empty_train_or_test",
        }]}

    candidates, fold_audit = _eligible_in_training(train, candidates_requested, min_fold_coverage)
    numeric_controls = _numeric_controls(train)
    categorical_controls = _categorical_controls(train, pooled=task.subset == "pooled")
    base_predictors = [*numeric_controls, *categorical_controls]
    full_predictors = [*numeric_controls, *candidates, *categorical_controls]
    try:
        base_hp, base_tuning = _tune(
            train, numeric_controls, categorical_controls, [], Cs, l1_ratios,
            inner_folds, seed + task.fold * 101, baseline=True,
        )
        full_hp, full_tuning = _tune(
            train, numeric_controls, categorical_controls, candidates, Cs, l1_ratios,
            inner_folds, seed + task.fold * 101 + 17, baseline=False,
        )
        baseline_optimised = _pipeline(
            numeric_controls, categorical_controls, C=base_hp.C, l1_ratio=None,
            random_state=seed + task.fold,
        )
        baseline_matched = _pipeline(
            numeric_controls, categorical_controls, C=full_hp.C,
            l1_ratio=full_hp.l1_ratio, random_state=seed + task.fold + 1,
        )
        full = _pipeline(
            [*numeric_controls, *candidates], categorical_controls,
            C=full_hp.C, l1_ratio=full_hp.l1_ratio,
            random_state=seed + task.fold + 2,
        )
        y_train = train[OUTCOME].astype(int).to_numpy()
        train_weight = _item_equal_weights(train)
        _fit_pipeline(baseline_optimised, train[base_predictors], y_train, train_weight)
        _fit_pipeline(baseline_matched, train[base_predictors], y_train, train_weight)
        _fit_pipeline(full, train[full_predictors], y_train, train_weight)
        p_baseline_optimised = baseline_optimised.predict_proba(test[base_predictors])[:, 1]
        p_baseline_matched = baseline_matched.predict_proba(test[base_predictors])[:, 1]
        p_full = full.predict_proba(test[full_predictors])[:, 1]
    except Exception as exc:
        return {"errors": [{
            "subset": task.subset, "scope": task.scope, "fold": task.fold,
            "status": f"fit_error:{type(exc).__name__}", "error": str(exc),
        }]}

    prediction_rows: list[dict[str, object]] = []
    test_weights = _item_equal_weights(test)
    for row_id, (_, row), weight, p0, pm, p1 in zip(
        test.index.astype(str), test.iterrows(), test_weights,
        p_baseline_optimised, p_baseline_matched, p_full
    ):
        prediction_rows.append({
            "subset": task.subset,
            "scope": task.scope,
            "fold": task.fold,
            "row_id": row_id,
            "set": row["set"],
            "item_key": row["item_key"],
            "outcome": int(row[OUTCOME]),
            "weight": float(weight),
            "prediction_baseline_optimised": float(p0),
            "prediction_baseline_matched": float(pm),
            "prediction_full": float(p1),
        })

    coefficient_rows = _extract_candidate_coefficients(full, candidates, task, active_threshold)
    # Add zero rows for fold-ineligible variables so stability denominators are honest.
    retained_set = set(candidates)
    for candidate in candidates_requested:
        if candidate in retained_set:
            continue
        coefficient_rows.append({
            "subset": task.subset,
            "scope": task.scope,
            "fold": task.fold,
            "candidate": candidate,
            "family": _family_for(candidate),
            "standardised_coefficient": 0.0,
            "selected_nonzero": False,
            "selected_active": False,
            "sign": 0,
        })

    family_prediction_rows: list[dict[str, object]] = []
    families = sorted({_family_for(column) for column in candidates})
    for family_index, family in enumerate(families):
        reduced_candidates = [column for column in candidates if _family_for(column) != family]
        reduced_predictors = [*numeric_controls, *reduced_candidates, *categorical_controls]
        reduced = _pipeline(
            [*numeric_controls, *reduced_candidates], categorical_controls,
            C=full_hp.C, l1_ratio=full_hp.l1_ratio,
            random_state=seed + task.fold * 1000 + family_index,
        )
        try:
            _fit_pipeline(reduced, train[reduced_predictors], y_train, _item_equal_weights(train))
            p_reduced = reduced.predict_proba(test[reduced_predictors])[:, 1]
        except Exception:
            continue
        for row_id, (_, row), weight, p in zip(
            test.index.astype(str), test.iterrows(), test_weights, p_reduced
        ):
            family_prediction_rows.append({
                "subset": task.subset,
                "scope": task.scope,
                "fold": task.fold,
                "row_id": row_id,
                "family_dropped": family,
                "outcome": int(row[OUTCOME]),
                "weight": float(weight),
                "prediction_family_dropped": float(p),
                "prediction_full": np.nan,
            })
    # Fill full predictions by row id without relying on family-loop ordering.
    full_by_row = {row["row_id"]: row["prediction_full"] for row in prediction_rows}
    for row in family_prediction_rows:
        row["prediction_full"] = full_by_row[row["row_id"]]

    variable_drop_rows: list[dict[str, object]] = []
    if bool(payload.get("variable_drop", True)):
        full_test_metrics = _weighted_metrics(
            test[OUTCOME].astype(int).to_numpy(), p_full, test_weights
        )
        for candidate_index, candidate in enumerate(candidates):
            reduced_candidates = [column for column in candidates if column != candidate]
            reduced_predictors = [*numeric_controls, *reduced_candidates, *categorical_controls]
            reduced = _pipeline(
                [*numeric_controls, *reduced_candidates], categorical_controls,
                C=full_hp.C, l1_ratio=full_hp.l1_ratio,
                random_state=seed + task.fold * 10000 + candidate_index,
            )
            try:
                _fit_pipeline(reduced, train[reduced_predictors], y_train, train_weight)
                p_reduced = reduced.predict_proba(test[reduced_predictors])[:, 1]
                reduced_metrics = _weighted_metrics(
                    test[OUTCOME].astype(int).to_numpy(), p_reduced, test_weights
                )
            except Exception:
                continue
            variable_drop_rows.append({
                "subset": task.subset,
                "scope": task.scope,
                "fold": task.fold,
                "candidate": candidate,
                "family": _family_for(candidate),
                "test_rows": int(len(test)),
                "test_items": int(test["item_key"].nunique()),
                "test_weight_sum": float(test_weights.sum()),
                "delta_log_loss_when_dropped": reduced_metrics["log_loss"] - full_test_metrics["log_loss"],
                "delta_brier_when_dropped": reduced_metrics["brier_score"] - full_test_metrics["brier_score"],
                "delta_accuracy_when_dropped": reduced_metrics["accuracy"] - full_test_metrics["accuracy"],
                "delta_auc_when_dropped": (
                    reduced_metrics["roc_auc"] - full_test_metrics["roc_auc"]
                    if np.isfinite(reduced_metrics["roc_auc"]) and np.isfinite(full_test_metrics["roc_auc"])
                    else np.nan
                ),
            })

    tuning_rows: list[dict[str, object]] = []
    for model_name, hp, tuning in (
        ("baseline", base_hp, base_tuning),
        ("full", full_hp, full_tuning),
    ):
        for _, row in tuning.iterrows():
            tuning_rows.append({
                "subset": task.subset,
                "scope": task.scope,
                "fold": task.fold,
                "model": model_name,
                "chosen": bool(
                    math.isclose(float(row["C"]), hp.C)
                    and (
                        (hp.l1_ratio is None and pd.isna(row["l1_ratio"]))
                        or (hp.l1_ratio is not None and math.isclose(float(row["l1_ratio"]), hp.l1_ratio))
                    )
                ),
                **row.to_dict(),
            })

    fold_audit_rows = [{
        "subset": task.subset,
        "scope": task.scope,
        "fold": task.fold,
        **row,
    } for row in fold_audit]

    return {
        "predictions": prediction_rows,
        "coefficients": coefficient_rows,
        "family_predictions": family_prediction_rows,
        "variable_drop": variable_drop_rows,
        "tuning": tuning_rows,
        "fold_feature_audit": fold_audit_rows,
        "folds": [{
            "subset": task.subset,
            "scope": task.scope,
            "fold": task.fold,
            "train_items": len(task.train_items),
            "test_items": len(task.test_items),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "retained_candidates": len(candidates),
            "optimised_baseline_C": base_hp.C,
            "matched_baseline_C": full_hp.C,
            "matched_baseline_l1_ratio": full_hp.l1_ratio,
            "full_C": full_hp.C,
            "full_l1_ratio": full_hp.l1_ratio,
            "status": "ok",
        }],
    }


def _outer_splits(data: pd.DataFrame, subset: str, folds: int, seed: int) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    work = data if subset == "pooled" else data[data["set"].eq(subset)]
    items = work[["set", "item_key"]].drop_duplicates()
    if subset == "people":
        ordered = sorted(items["item_key"].tolist(), key=lambda x: (_stable_hash(x, seed), x))
        all_items = set(ordered)
        return [(tuple(sorted(all_items - {item})), (item,)) for item in ordered]
    buckets: list[list[str]] = [[] for _ in range(min(folds, len(items)))]
    if subset == "pooled":
        for semantic_set, group in items.groupby("set"):
            ordered = sorted(group["item_key"].tolist(), key=lambda x: (_stable_hash(x, seed), x))
            for index, item in enumerate(ordered):
                buckets[index % len(buckets)].append(item)
    else:
        ordered = sorted(items["item_key"].tolist(), key=lambda x: (_stable_hash(x, seed), x))
        for index, item in enumerate(ordered):
            buckets[index % len(buckets)].append(item)
    all_items = set(items["item_key"])
    result = []
    for bucket in buckets:
        test = set(bucket)
        train = all_items - test
        if train and test:
            result.append((tuple(sorted(train)), tuple(sorted(test))))
    return result


def _summarise_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (subset, scope), group in predictions.groupby(["subset", "scope"]):
        y = group["outcome"].to_numpy(dtype=int)
        w = group["weight"].to_numpy(dtype=float)
        optimised = _weighted_metrics(y, group["prediction_baseline_optimised"].to_numpy(), w)
        matched = _weighted_metrics(y, group["prediction_baseline_matched"].to_numpy(), w)
        full = _weighted_metrics(y, group["prediction_full"].to_numpy(), w)
        rows.append({
            "subset": subset,
            "scope": scope,
            "outer_rows": int(len(group)),
            "outer_items": int(group["item_key"].nunique()),
            **{f"optimised_baseline_{key}": value for key, value in optimised.items()},
            **{f"matched_baseline_{key}": value for key, value in matched.items()},
            **{f"full_{key}": value for key, value in full.items()},
            "delta_log_loss_full_minus_matched_baseline": full["log_loss"] - matched["log_loss"],
            "delta_brier_full_minus_matched_baseline": full["brier_score"] - matched["brier_score"],
            "delta_accuracy_full_minus_matched_baseline": full["accuracy"] - matched["accuracy"],
            "delta_auc_full_minus_matched_baseline": (
                full["roc_auc"] - matched["roc_auc"]
                if np.isfinite(full["roc_auc"]) and np.isfinite(matched["roc_auc"]) else np.nan
            ),
            "delta_log_loss_full_minus_optimised_baseline": full["log_loss"] - optimised["log_loss"],
            "delta_brier_full_minus_optimised_baseline": full["brier_score"] - optimised["brier_score"],
            "delta_accuracy_full_minus_optimised_baseline": full["accuracy"] - optimised["accuracy"],
            "delta_auc_full_minus_optimised_baseline": (
                full["roc_auc"] - optimised["roc_auc"]
                if np.isfinite(full["roc_auc"]) and np.isfinite(optimised["roc_auc"]) else np.nan
            ),
        })
    return pd.DataFrame(rows)


def _summarise_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (subset, scope, candidate, family), group in coefficients.groupby(
        ["subset", "scope", "candidate", "family"]
    ):
        coef = group["standardised_coefficient"].to_numpy(dtype=float)
        nonzero = np.abs(coef) > 1e-8
        active = group["selected_active"].astype(bool).to_numpy()
        signs = np.sign(coef[nonzero])
        sign_consistency = (
            max(np.mean(signs > 0), np.mean(signs < 0)) if len(signs) else np.nan
        )
        rows.append({
            "subset": subset,
            "scope": scope,
            "candidate": candidate,
            "family": family,
            "outer_folds": int(len(group)),
            "nonzero_frequency": float(nonzero.mean()),
            "active_frequency": float(active.mean()),
            "positive_frequency": float((coef > 0).mean()),
            "negative_frequency": float((coef < 0).mean()),
            "sign_consistency_among_nonzero": sign_consistency,
            "median_standardised_coefficient": float(np.median(coef)),
            "mean_standardised_coefficient": float(np.mean(coef)),
            "q025_standardised_coefficient": float(np.quantile(coef, 0.025)),
            "q975_standardised_coefficient": float(np.quantile(coef, 0.975)),
            "median_absolute_coefficient": float(np.median(np.abs(coef))),
            "stability_score": float(active.mean() * np.median(np.abs(coef))),
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["subset", "scope", "stability_score", "active_frequency"],
            ascending=[True, True, False, False],
        )
    return result


def _summarise_family_selection(coefficients: pd.DataFrame) -> pd.DataFrame:
    if coefficients.empty:
        return pd.DataFrame()
    fold_family = coefficients.groupby(
        ["subset", "scope", "fold", "family"], as_index=False
    ).agg(
        family_selected_nonzero=("selected_nonzero", "max"),
        family_selected_active=("selected_active", "max"),
        family_l1_magnitude=("standardised_coefficient", lambda x: float(np.abs(x).sum())),
        family_max_abs=("standardised_coefficient", lambda x: float(np.abs(x).max())),
    )
    return fold_family.groupby(["subset", "scope", "family"], as_index=False).agg(
        outer_folds=("fold", "nunique"),
        nonzero_selection_frequency=("family_selected_nonzero", "mean"),
        active_selection_frequency=("family_selected_active", "mean"),
        median_family_l1_magnitude=("family_l1_magnitude", "median"),
        median_family_max_abs=("family_max_abs", "median"),
    ).sort_values(
        ["subset", "scope", "active_selection_frequency", "median_family_l1_magnitude"],
        ascending=[True, True, False, False],
    )


def _summarise_family_drop(family_predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if family_predictions.empty:
        return pd.DataFrame()
    for (subset, scope, family), group in family_predictions.groupby(
        ["subset", "scope", "family_dropped"]
    ):
        y = group["outcome"].to_numpy(dtype=int)
        w = group["weight"].to_numpy(dtype=float)
        full = _weighted_metrics(y, group["prediction_full"].to_numpy(), w)
        dropped = _weighted_metrics(y, group["prediction_family_dropped"].to_numpy(), w)
        rows.append({
            "subset": subset,
            "scope": scope,
            "family": family,
            "rows": int(len(group)),
            "delta_log_loss_when_dropped": dropped["log_loss"] - full["log_loss"],
            "delta_brier_when_dropped": dropped["brier_score"] - full["brier_score"],
            "delta_accuracy_when_dropped": dropped["accuracy"] - full["accuracy"],
            "delta_auc_when_dropped": (
                dropped["roc_auc"] - full["roc_auc"]
                if np.isfinite(dropped["roc_auc"]) and np.isfinite(full["roc_auc"]) else np.nan
            ),
            "full_log_loss": full["log_loss"],
            "dropped_log_loss": dropped["log_loss"],
        })
    return pd.DataFrame(rows).sort_values(
        ["subset", "scope", "delta_log_loss_when_dropped"],
        ascending=[True, True, False],
    )


def _weighted_group_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna()
    if not mask.any():
        return np.nan
    return float(np.average(values[mask].astype(float), weights=weights[mask].astype(float)))


def _summarise_variable_drop(variable_drop: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if variable_drop.empty:
        return pd.DataFrame()
    for (subset, scope, candidate, family), group in variable_drop.groupby(
        ["subset", "scope", "candidate", "family"]
    ):
        weights = group["test_weight_sum"]
        rows.append({
            "subset": subset,
            "scope": scope,
            "candidate": candidate,
            "family": family,
            "outer_folds": int(group["fold"].nunique()),
            "heldout_items": int(group["test_items"].sum()),
            "delta_log_loss_when_dropped": _weighted_group_mean(group["delta_log_loss_when_dropped"], weights),
            "delta_brier_when_dropped": _weighted_group_mean(group["delta_brier_when_dropped"], weights),
            "delta_accuracy_when_dropped": _weighted_group_mean(group["delta_accuracy_when_dropped"], weights),
            "delta_auc_when_dropped": _weighted_group_mean(group["delta_auc_when_dropped"], weights),
            "fraction_folds_log_loss_worse_when_dropped": float((group["delta_log_loss_when_dropped"] > 0).mean()),
            "median_delta_log_loss_when_dropped": float(group["delta_log_loss_when_dropped"].median()),
        })
    return pd.DataFrame(rows).sort_values(
        ["subset", "scope", "delta_log_loss_when_dropped"],
        ascending=[True, True, False],
    )


def _merge_variable_evidence(
    stability: pd.DataFrame, variable_drop: pd.DataFrame
) -> pd.DataFrame:
    if stability.empty:
        return pd.DataFrame()
    keys = ["subset", "scope", "candidate", "family"]
    result = stability.copy()
    if not variable_drop.empty:
        keep = [
            *keys, "delta_log_loss_when_dropped", "delta_brier_when_dropped",
            "delta_accuracy_when_dropped", "delta_auc_when_dropped",
            "fraction_folds_log_loss_worse_when_dropped",
        ]
        result = result.merge(variable_drop[keep], on=keys, how="left", validate="one_to_one")
    else:
        for column in (
            "delta_log_loss_when_dropped", "delta_brier_when_dropped",
            "delta_accuracy_when_dropped", "delta_auc_when_dropped",
            "fraction_folds_log_loss_worse_when_dropped",
        ):
            result[column] = np.nan
    result["rank_by_heldout_log_loss"] = result.groupby(["subset", "scope"])[
        "delta_log_loss_when_dropped"
    ].rank(method="min", ascending=False, na_option="bottom")
    result["rank_by_stability"] = result.groupby(["subset", "scope"])[
        "stability_score"
    ].rank(method="min", ascending=False, na_option="bottom")
    return result.sort_values(
        ["subset", "scope", "rank_by_heldout_log_loss", "rank_by_stability"]
    )


def _merge_family_evidence(
    selection: pd.DataFrame, family_drop: pd.DataFrame
) -> pd.DataFrame:
    if selection.empty:
        return pd.DataFrame()
    keys = ["subset", "scope", "family"]
    result = selection.copy()
    if not family_drop.empty:
        keep = [
            *keys, "delta_log_loss_when_dropped", "delta_brier_when_dropped",
            "delta_accuracy_when_dropped", "delta_auc_when_dropped",
        ]
        result = result.merge(family_drop[keep], on=keys, how="left", validate="one_to_one")
    result["rank_by_heldout_log_loss"] = result.groupby(["subset", "scope"])[
        "delta_log_loss_when_dropped"
    ].rank(method="min", ascending=False, na_option="bottom")
    return result.sort_values(["subset", "scope", "rank_by_heldout_log_loss"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Agnostic nested item-held-out elastic-net selection over representation, prompt, "
            "context and path-history dimensions. Task-context spread is treated as one candidate."
        )
    )
    parser.add_argument("--multidimensional-dir", type=Path, required=True)
    parser.add_argument(
        "--scopes", nargs="+",
        default=["representation_only", "predecision_all", "all_previous_dimensions"],
        choices=["representation_only", "predecision_all", "all_previous_dimensions"],
    )
    parser.add_argument("--pooled-item-folds", type=int, default=7)
    parser.add_argument("--number-item-folds", type=int, default=7)
    parser.add_argument("--inner-item-folds", type=int, default=5)
    parser.add_argument("--Cs", default="0.03,0.1,0.3,1,3")
    parser.add_argument("--l1-ratios", default="0.1,0.5,0.9")
    parser.add_argument("--min-feature-coverage", type=float, default=0.90)
    parser.add_argument("--min-fold-coverage", type=float, default=0.80)
    parser.add_argument("--active-coefficient-threshold", type=float, default=0.02)
    parser.add_argument(
        "--skip-variable-drop", action="store_true",
        help="Skip held-out drop-one-variable refits (faster, but less informative).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = args.multidimensional_dir.expanduser().resolve()
    source = source_dir / "multidimensional_common_sample.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}")
    data = _materialise_derived(pd.read_csv(source, low_memory=False))
    required = {OUTCOME, "set", "item", "item_key", "graph_key", "analysis_condition"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Common sample is missing required columns: {sorted(missing)}")
    candidate_audit, scopes = _discover_candidates(data, args.min_feature_coverage)
    selected_scopes = {scope: scopes[scope] for scope in args.scopes}
    for scope, columns in selected_scopes.items():
        if not columns:
            raise ValueError(f"No eligible candidates for scope {scope!r}.")

    Cs = [float(value) for value in args.Cs.split(",") if value.strip()]
    l1_ratios = [float(value) for value in args.l1_ratios.split(",") if value.strip()]
    tasks: list[OuterTask] = []
    for scope in args.scopes:
        for subset, folds in (
            ("pooled", args.pooled_item_folds),
            ("people", 9999),
            ("numbers", args.number_item_folds),
        ):
            for fold, (train_items, test_items) in enumerate(
                _outer_splits(data, subset, folds, args.seed)
            ):
                tasks.append(OuterTask(subset, scope, fold, train_items, test_items))

    payloads = [{
        "source": str(source),
        "subset": task.subset,
        "scope": task.scope,
        "fold": task.fold,
        "train_items": task.train_items,
        "test_items": task.test_items,
        "candidates": selected_scopes[task.scope],
        "min_fold_coverage": args.min_fold_coverage,
        "Cs": Cs,
        "l1_ratios": l1_ratios,
        "inner_folds": args.inner_item_folds,
        "active_threshold": args.active_coefficient_threshold,
        "variable_drop": not args.skip_variable_drop,
        "seed": args.seed,
    } for task in tasks]

    workers = (os.cpu_count() or 1) if args.jobs == -1 else max(1, args.jobs)
    workers = min(workers, len(payloads))
    print("[agnostic-selection] Design:")
    print({
        "rows": len(data),
        "items": int(data["item_key"].nunique()),
        "people_items": int(data.loc[data["set"].eq("people"), "item_key"].nunique()),
        "number_items": int(data.loc[data["set"].eq("numbers"), "item_key"].nunique()),
        "scopes": {scope: len(columns) for scope, columns in selected_scopes.items()},
        "outer_tasks": len(payloads),
        "workers": workers,
    })

    collected: dict[str, list[dict[str, object]]] = {
        "predictions": [], "coefficients": [], "family_predictions": [],
        "variable_drop": [], "tuning": [], "fold_feature_audit": [], "folds": [], "errors": [],
    }
    if workers == 1:
        results = [_outer_worker(payload) for payload in payloads]
        for result in results:
            for key, rows in result.items():
                collected.setdefault(key, []).extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_outer_worker, payload): index for index, payload in enumerate(payloads)}
            completed = 0
            for future in as_completed(futures):
                completed += 1
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"errors": [{
                        "status": f"worker_error:{type(exc).__name__}", "error": str(exc),
                        "payload_index": futures[future],
                    }]}
                for key, rows in result.items():
                    collected.setdefault(key, []).extend(rows)
                if completed % 5 == 0 or completed == len(futures):
                    print(f"[agnostic-selection] Completed {completed}/{len(futures)} outer tasks.")

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    frames = {key: pd.DataFrame(rows) for key, rows in collected.items()}
    # Raw family-drop predictions are used to build the summary but are not
    # written by default because they can be very large on the real sample.
    for key, frame in frames.items():
        if key == "family_predictions":
            continue
        if key == "errors" and frame.empty:
            frame = pd.DataFrame(columns=[
                "subset", "scope", "fold", "status", "error", "payload_index"
            ])
        frame.to_csv(output / f"agnostic_{key}.csv", index=False)
    candidate_audit.to_csv(output / "agnostic_candidate_audit.csv", index=False)
    scope_rows = [
        {"scope": scope, "candidate": column, "family": _family_for(column)}
        for scope, columns in selected_scopes.items() for column in columns
    ]
    pd.DataFrame(scope_rows).to_csv(output / "agnostic_scope_candidates.csv", index=False)

    predictions = frames["predictions"]
    coefficients = frames["coefficients"]
    family_predictions = frames["family_predictions"]
    variable_drop_folds = frames["variable_drop"]
    performance = _summarise_predictions(predictions) if not predictions.empty else pd.DataFrame()
    variable_stability = _summarise_coefficients(coefficients) if not coefficients.empty else pd.DataFrame()
    family_selection = _summarise_family_selection(coefficients)
    family_drop = _summarise_family_drop(family_predictions)
    variable_drop = _summarise_variable_drop(variable_drop_folds)
    variable_evidence = _merge_variable_evidence(variable_stability, variable_drop)
    family_evidence = _merge_family_evidence(family_selection, family_drop)
    performance.to_csv(output / "agnostic_outer_performance.csv", index=False)
    variable_stability.to_csv(output / "agnostic_variable_stability.csv", index=False)
    family_selection.to_csv(output / "agnostic_family_selection.csv", index=False)
    family_drop.to_csv(output / "agnostic_family_drop_importance.csv", index=False)
    variable_drop.to_csv(output / "agnostic_variable_drop_importance.csv", index=False)
    variable_evidence.to_csv(output / "agnostic_variable_evidence.csv", index=False)
    family_evidence.to_csv(output / "agnostic_family_evidence.csv", index=False)

    metadata = {
        "source_multidimensional_dir": str(source_dir),
        "source_file": str(source),
        "outcome": OUTCOME,
        "method": "nested item-held-out elastic-net logistic regression with item-equal decision weights",
        "scopes": selected_scopes,
        "numeric_controls": [column for column in DEFAULT_NUMERIC_CONTROLS if column in data],
        "categorical_controls": [column for column in DEFAULT_CATEGORICAL_CONTROLS if column in data],
        "pooled_item_folds": args.pooled_item_folds,
        "number_item_folds": args.number_item_folds,
        "people_outer_split": "leave-one-item-out",
        "inner_item_folds": args.inner_item_folds,
        "Cs": Cs,
        "l1_ratios": l1_ratios,
        "active_coefficient_threshold": args.active_coefficient_threshold,
        "variable_drop_importance": not args.skip_variable_drop,
        "seed": args.seed,
        "important_note": (
            "This is an exploratory predictive-selection analysis. Task-context spread is not "
            "privileged. Coefficient stability and held-out family-drop performance are primary; "
            "ordinary p-values are intentionally not reported."
        ),
    }
    (output / "agnostic_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[agnostic-selection] Outer item-held-out performance:")
    if not performance.empty:
        print(performance[[
            "subset", "scope", "outer_items",
            "delta_log_loss_full_minus_matched_baseline",
            "delta_brier_full_minus_matched_baseline",
            "delta_accuracy_full_minus_matched_baseline",
            "delta_auc_full_minus_matched_baseline",
        ]].to_string(index=False))
    print("[agnostic-selection] Highest-stability variables:")
    if not variable_stability.empty:
        top = variable_stability.groupby(["subset", "scope"], group_keys=False).head(8)
        print(top[[
            "subset", "scope", "candidate", "family", "active_frequency",
            "sign_consistency_among_nonzero", "median_standardised_coefficient",
            "stability_score",
        ]].to_string(index=False))
    print("[agnostic-selection] Strongest held-out variable-drop effects:")
    if not variable_drop.empty:
        top_variable = variable_drop.groupby(["subset", "scope"], group_keys=False).head(8)
        print(top_variable[[
            "subset", "scope", "candidate", "family",
            "delta_log_loss_when_dropped", "delta_brier_when_dropped",
            "delta_auc_when_dropped", "fraction_folds_log_loss_worse_when_dropped",
        ]].to_string(index=False))
    print("[agnostic-selection] Strongest held-out family-drop effects:")
    if not family_drop.empty:
        top_family = family_drop.groupby(["subset", "scope"], group_keys=False).head(5)
        print(top_family[[
            "subset", "scope", "family", "delta_log_loss_when_dropped",
            "delta_brier_when_dropped", "delta_auc_when_dropped",
        ]].to_string(index=False))
    if not frames["errors"].empty:
        print(f"[agnostic-selection] WARNING: {len(frames['errors'])} outer tasks reported errors.")
    print(f"[agnostic-selection] Results written to {output}")


if __name__ == "__main__":
    main()
