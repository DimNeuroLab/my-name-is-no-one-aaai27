from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from .actual_performance import _csv_values, filter_actual_performance_conditions


GEOMETRY_COLUMNS = (
    "experiment_spread",
    "generic_spread",
    "generic_minus_task_spread",
    "centroid_shift_cosine_distance",
    "cosine_energy_distance",
    "cross_domain_knn_mixing",
    "relative_shift",
)

DECISION_NUMERIC_CONTROLS = (
    "origin_degree",
    "origin_is_reward",
    "decision_index",
    "total_rewards",
    "prior_path_nodes",
    "input_context_words",
    "label_unrelated_graph_fraction",
    "label_prior_occurrences_before_definition",
)

TRIAL_NUMERIC_CONTROLS = (
    "total_rewards",
    "path_length",
    "input_context_words",
    "mean_origin_degree",
    "mean_decision_index",
)


def _normal_p(z: float) -> float:
    return float(2.0 * norm.sf(abs(float(z))))


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _safe_zscore(series: pd.Series, mean: float | None = None, sd: float | None = None) -> tuple[pd.Series, float, float]:
    numeric = _safe_numeric(series)
    observed = numeric.dropna()
    if mean is None:
        mean = float(observed.mean()) if len(observed) else 0.0
    if sd is None:
        sd = float(observed.std(ddof=0)) if len(observed) else 0.0
    if not np.isfinite(sd) or sd <= 1e-12:
        return pd.Series(0.0, index=series.index, dtype=float), float(mean), float(sd)
    return (numeric - mean) / sd, float(mean), float(sd)


def _depth_text(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    formatted = numeric.map(
        lambda value: str(int(value))
        if pd.notna(value) and float(value).is_integer()
        else str(value)
    )
    return formatted.where(numeric.notna(), values.fillna("<missing>").astype(str))


def _construct_analysis_condition(frame: pd.DataFrame, match_grid_depth: bool) -> pd.DataFrame:
    data = frame.copy()
    if "performance_condition" not in data:
        required = [
            "model", "strategy", "graph_description_order",
            "output_format", "task_desc_id",
        ]
        missing = [column for column in required if column not in data]
        if missing:
            raise ValueError(
                "Cannot construct performance_condition; missing: " + ", ".join(missing)
            )
        data["performance_condition"] = data[required].astype(str).agg("|".join, axis=1)
    if match_grid_depth:
        for column in ("grid_size", "depth_id"):
            if column not in data:
                raise ValueError(
                    f"--match-grid-depth requires {column!r}. Re-run actual_performance "
                    "with --stratify-grid-depth."
                )
        data["analysis_condition"] = (
            data["performance_condition"].astype(str)
            + "|grid=" + data["grid_size"].fillna("<missing>").astype(str)
            + "|depth=" + _depth_text(data["depth_id"])
        )
    else:
        data["analysis_condition"] = data["performance_condition"].astype(str)
    return data


def _read_run_frames(run_dirs: Sequence[Path], run_labels: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    decision_frames: list[pd.DataFrame] = []
    item_frames: list[pd.DataFrame] = []
    for directory, label in zip(run_dirs, run_labels):
        directory = directory.expanduser().resolve()
        decision_path = directory / "actual_thinkahead_decisions.csv"
        item_path = directory / "actual_thinkahead_item_condition_performance.csv"
        if not decision_path.exists():
            raise FileNotFoundError(f"Missing decision-level file: {decision_path}")
        if not item_path.exists():
            raise FileNotFoundError(f"Missing item-condition file: {item_path}")
        decisions = pd.read_csv(decision_path, low_memory=False)
        items = pd.read_csv(item_path, low_memory=False)
        decisions["source_run"] = label
        items["source_run"] = label
        decision_frames.append(decisions)
        item_frames.append(items)
    return (
        pd.concat(decision_frames, ignore_index=True, sort=False),
        pd.concat(item_frames, ignore_index=True, sort=False),
    )


def prepare_confirmatory_frames(
    run_dirs: Sequence[str | Path],
    run_labels: Sequence[str] | None = None,
    models: Sequence[str] | str | None = None,
    strategies: Sequence[str] | str | None = None,
    graph_namings: Sequence[str] | str | None = None,
    graph_description_orders: Sequence[str] | str | None = None,
    output_formats: Sequence[str] | str | None = None,
    task_desc_ids: Sequence[str] | str | None = None,
    grid_sizes: Sequence[str] | str | None = None,
    depth_ids: Sequence[str] | str | None = None,
    require_shared_conditions: bool = True,
    shared_sets: Sequence[str] | str | None = ("people", "numbers"),
    match_grid_depth: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, match and join decision/trial behaviour to item geometry.

    Geometry is taken from the already-filtered item-condition files. Behavioural
    conditions are matched before any model is fitted. The returned decision frame
    contains only conditions retained in every requested semantic set.
    """
    paths = [Path(value) for value in run_dirs]
    labels = list(run_labels or [path.name for path in paths])
    if len(labels) != len(paths):
        raise ValueError("run_labels must match run_dirs in length.")
    decisions, items = _read_run_frames(paths, labels)

    items, coverage = filter_actual_performance_conditions(
        items,
        models=models,
        strategies=strategies,
        graph_description_orders=graph_description_orders,
        output_formats=output_formats,
        task_desc_ids=task_desc_ids,
        graph_namings=graph_namings,
        grid_sizes=grid_sizes,
        depth_ids=depth_ids,
        require_shared_conditions=require_shared_conditions,
        shared_sets=shared_sets,
        match_grid_depth=match_grid_depth,
    )
    if items.empty:
        raise ValueError("No item-condition rows remain after confirmatory matching.")

    decisions = _construct_analysis_condition(decisions, match_grid_depth=match_grid_depth)
    filters = {
        "model": _csv_values(models),
        "strategy": _csv_values(strategies),
        "graph_naming": _csv_values(graph_namings),
        "graph_description_order": _csv_values(graph_description_orders),
        "output_format": _csv_values(output_formats),
        "task_desc_id": _csv_values(task_desc_ids),
        "grid_size": _csv_values(grid_sizes),
        "depth_id": _csv_values(depth_ids),
    }
    for column, values in filters.items():
        if values:
            decisions = decisions[decisions[column].astype(str).isin(values)].copy()
    retained_conditions = set(items["analysis_condition"].astype(str))
    decisions = decisions[
        decisions["analysis_condition"].astype(str).isin(retained_conditions)
    ].copy()

    # The geometry fields are item-level. Require one unique value per set/item,
    # even though the source item-condition table repeats them across conditions.
    available_geometry = [column for column in GEOMETRY_COLUMNS if column in items]
    geometry = (
        items[["set", "item", "item_key", *available_geometry]]
        .drop_duplicates(["set", "item"])
        .copy()
    )
    # CSV type inference often loads numeric graph labels as int/float while
    # decision extraction stores all labels as strings. Normalise both sides
    # before the join so random-number rows are not silently discarded.
    geometry["set"] = geometry["set"].astype(str)
    geometry["item"] = geometry["item"].map(
        lambda value: str(int(value))
        if pd.notna(value) and isinstance(value, (int, float, np.integer, np.floating))
        and float(value).is_integer()
        else str(value)
    )
    geometry["item_key"] = geometry["set"] + "::" + geometry["item"]
    duplicate_check = items.groupby(["set", "item"])[available_geometry].nunique(dropna=False)
    if not duplicate_check.empty and (duplicate_check > 1).any().any():
        raise ValueError("Geometry is not constant within set/item in the supplied runs.")

    decisions["set"] = decisions["set"].astype(str)
    decisions["item"] = decisions["item"].astype(str)
    decisions["item_key"] = decisions["set"] + "::" + decisions["item"]
    decisions = decisions.merge(
        geometry.drop(columns=["item_key"], errors="ignore"),
        on=["set", "item"],
        how="inner",
        validate="many_to_one",
    )
    if decisions.empty:
        raise ValueError("No decision rows matched the retained item geometry.")

    decisions["graph_key"] = decisions["trial_id"].astype(str)
    decisions["condition_key"] = decisions["analysis_condition"].astype(str)
    decisions["trial_key"] = decisions["source_run"].astype(str) + "::" + decisions["trial_instance"].astype(str)
    decisions["planning_decision_correct"] = _safe_numeric(
        decisions["planning_decision_correct"]
    ).astype(float)
    decisions["first_failure"] = _safe_numeric(decisions["is_first_failure"]).astype(float)

    # Trial-level success uses the mean task spread among labels encountered as
    # decision origins. This is a secondary estimand, not the primary item effect.
    trial_rows: list[dict[str, object]] = []
    for trial_key, group in decisions.groupby("trial_key", sort=False):
        first = group.sort_values("decision_index").iloc[0]
        trial_rows.append({
            "trial_key": trial_key,
            "set": str(first["set"]),
            "source_run": str(first["source_run"]),
            "graph_key": str(first["graph_key"]),
            "analysis_condition": str(first["analysis_condition"]),
            "performance_condition": str(first["performance_condition"]),
            "grid_size": str(first.get("grid_size", "")),
            "depth_id": first.get("depth_id", np.nan),
            "start_item": str(first["item"]),
            "start_item_key": str(first["item_key"]),
            "task_success": float(_safe_numeric(group["trial_success"]).iloc[0]),
            "trial_reward_fraction": float(_safe_numeric(group["trial_reward_fraction"]).iloc[0]),
            "mean_experiment_spread": float(_safe_numeric(group["experiment_spread"]).mean()),
            "max_experiment_spread": float(_safe_numeric(group["experiment_spread"]).max()),
            "start_experiment_spread": float(first["experiment_spread"]),
            "mean_spread_gap": float(_safe_numeric(group["generic_minus_task_spread"]).mean())
            if "generic_minus_task_spread" in group else np.nan,
            "total_rewards": float(_safe_numeric(group["total_rewards"]).mean()),
            "path_length": float(_safe_numeric(group["path_length"]).mean()),
            "input_context_words": float(_safe_numeric(group.get("input_context_words", pd.Series(np.nan, index=group.index))).mean()),
            "mean_origin_degree": float(_safe_numeric(group["origin_degree"]).mean()),
            "mean_decision_index": float(_safe_numeric(group["decision_index"]).mean()),
            "n_decisions": int(len(group)),
        })
    trials = pd.DataFrame(trial_rows)
    return decisions.reset_index(drop=True), trials.reset_index(drop=True), coverage


def deterministic_condition_split(
    conditions: Iterable[str],
    holdout_fraction: float,
    seed: int = 42,
    validation_conditions: Sequence[str] | None = None,
) -> pd.DataFrame:
    values = sorted({str(value) for value in conditions})
    explicit = {str(value) for value in (validation_conditions or [])}
    rows: list[dict[str, object]] = []
    for condition in values:
        if explicit:
            split = "validation" if condition in explicit else "development"
            score = np.nan
        else:
            digest = hashlib.sha256(f"{seed}|{condition}".encode("utf-8")).hexdigest()
            score = int(digest[:16], 16) / float(16**16 - 1)
            split = "development"
        rows.append({"analysis_condition": condition, "split": split, "hash_score": score})
    result = pd.DataFrame(rows)
    if len(result) >= 2 and not explicit and 0 < holdout_fraction < 1:
        n_validation = int(round(len(result) * float(holdout_fraction)))
        n_validation = min(len(result) - 1, max(1, n_validation))
        validation_index = result.nsmallest(n_validation, "hash_score").index
        result.loc[validation_index, "split"] = "validation"
    return result


def _build_glmm_formula(data: pd.DataFrame, outcome: str, predictor: str, trial_level: bool) -> tuple[str, dict[str, str], list[str]]:
    work = data
    controls_source = TRIAL_NUMERIC_CONTROLS if trial_level else DECISION_NUMERIC_CONTROLS
    terms = [predictor, "C(set)"]
    used_controls: list[str] = []
    for column in controls_source:
        if column not in work:
            continue
        numeric = _safe_numeric(work[column])
        if numeric.notna().sum() < 2 or float(numeric.std(ddof=0)) <= 1e-12:
            continue
        zname = f"z_{column}"
        work[zname], _, _ = _safe_zscore(numeric)
        work[zname] = work[zname].fillna(0.0)
        terms.append(zname)
        used_controls.append(zname)
    formula = f"{outcome} ~ " + " + ".join(terms)
    if trial_level:
        vc = {
            "start_item": "0 + C(start_item_key)",
            "graph": "0 + C(graph_key)",
            "condition": "0 + C(analysis_condition)",
        }
    else:
        vc = {
            "item": "0 + C(item_key)",
            "graph": "0 + C(graph_key)",
            "condition": "0 + C(analysis_condition)",
        }
    return formula, vc, used_controls


def _fit_one_glmm(payload: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    data = pd.DataFrame(payload["data"]).copy()
    outcome = str(payload["outcome"])
    predictor_column = str(payload["predictor_column"])
    model_name = str(payload["model_name"])
    trial_level = bool(payload["trial_level"])
    predictor_name = (
        "z_spread_gap"
        if predictor_column in {"generic_minus_task_spread", "mean_spread_gap"}
        else "z_task_context_spread"
    )
    data[predictor_name], predictor_mean, predictor_sd = _safe_zscore(data[predictor_column])
    required = [outcome, predictor_name, "set", "graph_key", "analysis_condition"]
    required.append("start_item_key" if trial_level else "item_key")
    data = data.dropna(subset=required).reset_index(drop=True)
    if len(data) < 20 or data[outcome].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), {
            "model": model_name,
            "outcome": outcome,
            "status": "insufficient_binary_variation",
            "n_rows": int(len(data)),
        }
    formula, vc, controls = _build_glmm_formula(
        data, outcome=outcome, predictor=predictor_name, trial_level=trial_level
    )
    try:
        model = BinomialBayesMixedGLM.from_formula(formula, vc, data, vcp_p=1, fe_p=2)
        result = model.fit_vb()
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), {
            "model": model_name,
            "outcome": outcome,
            "status": f"fit_error:{type(exc).__name__}",
            "error": str(exc),
            "n_rows": int(len(data)),
            "formula": formula,
        }

    fixed_rows: list[dict[str, object]] = []
    for name, estimate, sd in zip(model.exog_names, result.fe_mean, result.fe_sd):
        z = float(estimate / sd) if sd > 0 else np.nan
        fixed_rows.append({
            "model": model_name,
            "outcome": outcome,
            "term": name,
            "posterior_mean": float(estimate),
            "posterior_sd": float(sd),
            "z_approx": z,
            "p_normal_approx": _normal_p(z) if np.isfinite(z) else np.nan,
            "credible_95_low": float(estimate - 1.96 * sd),
            "credible_95_high": float(estimate + 1.96 * sd),
            "odds_ratio": float(math.exp(estimate)),
            "odds_ratio_95_low": float(math.exp(estimate - 1.96 * sd)),
            "odds_ratio_95_high": float(math.exp(estimate + 1.96 * sd)),
            "is_primary_term": name == predictor_name,
        })

    variance_rows: list[dict[str, object]] = []
    for name, log_sd, posterior_sd in zip(model.vcp_names, result.vcp_mean, result.vcp_sd):
        variance_rows.append({
            "model": model_name,
            "outcome": outcome,
            "random_effect": name,
            "posterior_log_sd_mean": float(log_sd),
            "posterior_log_sd_sd": float(posterior_sd),
            "random_intercept_sd": float(math.exp(log_sd)),
        })

    optim = getattr(result, "optim_retvals", {}) or {}
    model_row = {
        "model": model_name,
        "outcome": outcome,
        "status": "ok" if bool(optim.get("success", True)) else "optimisation_warning",
        "n_rows": int(len(data)),
        "n_positive": int(_safe_numeric(data[outcome]).sum()),
        "event_rate": float(_safe_numeric(data[outcome]).mean()),
        "n_items": int(data[("start_item_key" if trial_level else "item_key")].nunique()),
        "n_graphs": int(data["graph_key"].nunique()),
        "n_conditions": int(data["analysis_condition"].nunique()),
        "predictor_column": predictor_column,
        "predictor_mean": predictor_mean,
        "predictor_sd": predictor_sd,
        "formula": formula,
        "variance_components": ",".join(vc),
        "numeric_controls": ",".join(controls),
        "fit_method": "statsmodels BinomialBayesMixedGLM variational Bayes",
        "optim_message": str(optim.get("message", "")),
    }
    return pd.DataFrame(fixed_rows), pd.DataFrame(variance_rows), model_row


def fit_confirmatory_glmms(
    decisions: pd.DataFrame,
    trials: pd.DataFrame,
    jobs: int = 1,
    include_gap_sensitivity: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    specifications = [
        {
            "data": decisions.to_dict(orient="list"),
            "outcome": "planning_decision_correct",
            "predictor_column": "experiment_spread",
            "model_name": "primary_decision_accuracy_task_spread",
            "trial_level": False,
        },
        {
            "data": decisions.to_dict(orient="list"),
            "outcome": "first_failure",
            "predictor_column": "experiment_spread",
            "model_name": "secondary_first_failure_hazard_task_spread",
            "trial_level": False,
        },
        {
            "data": trials.to_dict(orient="list"),
            "outcome": "task_success",
            "predictor_column": "mean_experiment_spread",
            "model_name": "secondary_trial_success_mean_task_spread",
            "trial_level": True,
        },
    ]
    if include_gap_sensitivity:
        specifications.extend([
            {
                "data": decisions.to_dict(orient="list"),
                "outcome": "planning_decision_correct",
                "predictor_column": "generic_minus_task_spread",
                "model_name": "sensitivity_decision_accuracy_spread_gap",
                "trial_level": False,
            },
            {
                "data": trials.to_dict(orient="list"),
                "outcome": "task_success",
                "predictor_column": "mean_spread_gap",
                "model_name": "sensitivity_trial_success_spread_gap",
                "trial_level": True,
            },
        ])

    worker_count = os.cpu_count() or 1 if int(jobs) == -1 else max(1, int(jobs))
    results: list[tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]] = []
    if worker_count == 1 or len(specifications) == 1:
        results = [_fit_one_glmm(specification) for specification in specifications]
    else:
        with ProcessPoolExecutor(max_workers=min(worker_count, len(specifications))) as executor:
            futures = [executor.submit(_fit_one_glmm, specification) for specification in specifications]
            for future in as_completed(futures):
                results.append(future.result())
    fixed = pd.concat([value[0] for value in results if not value[0].empty], ignore_index=True) if any(not value[0].empty for value in results) else pd.DataFrame()
    variance = pd.concat([value[1] for value in results if not value[1].empty], ignore_index=True) if any(not value[1].empty for value in results) else pd.DataFrame()
    models = pd.DataFrame([value[2] for value in results])
    return fixed, variance, models


def _heldout_pipeline(
    numeric_columns: list[str], categorical_columns: list[str]
) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transform = ColumnTransformer([
        ("numeric", numeric, numeric_columns),
        ("categorical", categorical, categorical_columns),
    ])
    return Pipeline([
        ("features", transform),
        ("model", LogisticRegression(max_iter=3000, C=1.0, solver="liblinear")),
    ])


def _prediction_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probability, 1e-8, 1 - 1e-8)
    prediction = (clipped >= 0.5).astype(int)
    return {
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, clipped)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "roc_auc": float(roc_auc_score(y_true, clipped)) if len(np.unique(y_true)) == 2 else np.nan,
    }


def heldout_validation(
    decisions: pd.DataFrame,
    trials: pd.DataFrame,
    split: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    tasks = [
        (
            decisions, "planning_decision_correct", "experiment_spread",
            list(DECISION_NUMERIC_CONTROLS),
            ["set", "grid_size", "depth_id", "graph_description_order", "task_desc_id"],
            "decision_accuracy",
        ),
        (
            decisions, "first_failure", "experiment_spread",
            list(DECISION_NUMERIC_CONTROLS),
            ["set", "grid_size", "depth_id", "graph_description_order", "task_desc_id"],
            "first_failure_hazard",
        ),
        (
            trials, "task_success", "mean_experiment_spread",
            list(TRIAL_NUMERIC_CONTROLS),
            ["set", "grid_size", "depth_id"],
            "trial_success",
        ),
    ]
    for data, outcome, predictor, numeric_controls, categorical, task_name in tasks:
        work = data.merge(split[["analysis_condition", "split"]], on="analysis_condition", how="inner")
        work = work.dropna(subset=[outcome]).copy()
        train = work[work["split"].eq("development")].copy()
        test = work[work["split"].eq("validation")].copy()
        if len(train) < 20 or len(test) < 10 or train[outcome].nunique() < 2:
            rows.append({
                "task": task_name,
                "status": "insufficient_split_data",
                "development_rows": int(len(train)),
                "validation_rows": int(len(test)),
            })
            continue
        numeric_controls = [column for column in numeric_controls if column in work]
        categorical = [column for column in categorical if column in work]
        for model_name, numerics in (
            ("baseline_without_task_spread", numeric_controls),
            ("full_with_task_spread", [predictor, *numeric_controls]),
        ):
            pipeline = _heldout_pipeline(numerics, categorical)
            pipeline.fit(train[[*numerics, *categorical]], train[outcome].astype(int))
            probability = pipeline.predict_proba(test[[*numerics, *categorical]])[:, 1]
            metrics = _prediction_metrics(test[outcome].astype(int).to_numpy(), probability)
            rows.append({
                "task": task_name,
                "model": model_name,
                "status": "ok",
                "development_rows": int(len(train)),
                "validation_rows": int(len(test)),
                "development_conditions": int(train["analysis_condition"].nunique()),
                "validation_conditions": int(test["analysis_condition"].nunique()),
                **metrics,
            })
    result = pd.DataFrame(rows)
    if not result.empty and "model" in result:
        comparisons: list[dict[str, object]] = []
        for task, group in result[result["status"].eq("ok")].groupby("task"):
            indexed = group.set_index("model")
            if {
                "baseline_without_task_spread", "full_with_task_spread"
            }.issubset(indexed.index):
                baseline = indexed.loc["baseline_without_task_spread"]
                full = indexed.loc["full_with_task_spread"]
                comparisons.append({
                    "task": task,
                    "model": "task_spread_increment",
                    "status": "ok",
                    "development_rows": int(full["development_rows"]),
                    "validation_rows": int(full["validation_rows"]),
                    "development_conditions": int(full["development_conditions"]),
                    "validation_conditions": int(full["validation_conditions"]),
                    "log_loss": float(full["log_loss"] - baseline["log_loss"]),
                    "brier_score": float(full["brier_score"] - baseline["brier_score"]),
                    "accuracy": float(full["accuracy"] - baseline["accuracy"]),
                    "roc_auc": float(full["roc_auc"] - baseline["roc_auc"])
                    if pd.notna(full["roc_auc"]) and pd.notna(baseline["roc_auc"]) else np.nan,
                })
        if comparisons:
            result = pd.concat([result, pd.DataFrame(comparisons)], ignore_index=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Confirmatory task-context-spread analysis using actual ThinkAhead "
            "decisions, binomial mixed models, and condition-held-out validation."
        )
    )
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--run-labels", nargs="+")
    parser.add_argument("--models", default="gpt-4.1-2025-04-14")
    parser.add_argument("--strategies", default="CoTStrategy")
    parser.add_argument("--graph-namings", default="names_naming,random_naming")
    parser.add_argument("--graph-description-orders")
    parser.add_argument("--output-formats")
    parser.add_argument("--task-desc-ids")
    parser.add_argument("--grid-sizes")
    parser.add_argument("--depth-ids")
    parser.add_argument("--shared-sets", default="people,numbers")
    parser.add_argument("--require-shared-conditions", action="store_true", default=True)
    parser.add_argument("--no-require-shared-conditions", action="store_false", dest="require_shared_conditions")
    parser.add_argument("--match-grid-depth", action="store_true", default=True)
    parser.add_argument("--no-match-grid-depth", action="store_false", dest="match_grid_depth")
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument(
        "--validation-conditions-file",
        type=Path,
        help="Optional text/CSV file containing exact analysis_condition values for validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel GLMM jobs; use -1 for all cores.")
    parser.add_argument("--no-gap-sensitivity", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _read_validation_conditions(path: Path | None) -> list[str]:
    if path is None:
        return []
    path = path.expanduser().resolve()
    if path.suffix.casefold() == ".csv":
        frame = pd.read_csv(path, low_memory=False)
        column = "analysis_condition" if "analysis_condition" in frame else frame.columns[0]
        return frame[column].dropna().astype(str).tolist()
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    labels = args.run_labels or [path.name for path in args.run_dirs]
    decisions, trials, coverage = prepare_confirmatory_frames(
        args.run_dirs,
        run_labels=labels,
        models=args.models,
        strategies=args.strategies,
        graph_namings=args.graph_namings,
        graph_description_orders=args.graph_description_orders,
        output_formats=args.output_formats,
        task_desc_ids=args.task_desc_ids,
        grid_sizes=args.grid_sizes,
        depth_ids=args.depth_ids,
        require_shared_conditions=args.require_shared_conditions,
        shared_sets=args.shared_sets,
        match_grid_depth=args.match_grid_depth,
    )
    validation_conditions = _read_validation_conditions(args.validation_conditions_file)
    split = deterministic_condition_split(
        decisions["analysis_condition"],
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        validation_conditions=validation_conditions,
    )
    fixed, variance, models = fit_confirmatory_glmms(
        decisions,
        trials,
        jobs=args.jobs,
        include_gap_sensitivity=not args.no_gap_sensitivity,
    )
    validation = heldout_validation(decisions, trials, split)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(output_dir / "confirmatory_decision_level.csv", index=False)
    trials.to_csv(output_dir / "confirmatory_trial_level.csv", index=False)
    coverage.to_csv(output_dir / "confirmatory_condition_coverage.csv", index=False)
    split.to_csv(output_dir / "confirmatory_condition_split.csv", index=False)
    if not fixed.empty:
        fixed.to_csv(output_dir / "confirmatory_glmm_fixed_effects.csv", index=False)
    if not variance.empty:
        variance.to_csv(output_dir / "confirmatory_glmm_variance_components.csv", index=False)
    models.to_csv(output_dir / "confirmatory_glmm_models.csv", index=False)
    validation.to_csv(output_dir / "confirmatory_holdout_metrics.csv", index=False)
    metadata = {
        "run_dirs": [str(path.expanduser()) for path in args.run_dirs],
        "run_labels": labels,
        "primary_predictor": "experiment_spread (task-context spread)",
        "primary_outcome": "decision-level planning_decision_correct",
        "secondary_outcomes": ["decision-level first_failure", "trial-level task_success"],
        "primary_model": "binomial mixed model with random intercepts for item, graph, and matched condition",
        "gap_role": "alternative sensitivity formulation; not a second primary hypothesis",
        "condition_filters": {
            "models": args.models,
            "strategies": args.strategies,
            "graph_namings": args.graph_namings,
            "shared_sets": args.shared_sets,
            "match_grid_depth": bool(args.match_grid_depth),
            "require_shared_conditions": bool(args.require_shared_conditions),
        },
        "holdout": {
            "fraction": args.holdout_fraction,
            "seed": args.seed,
            "explicit_validation_conditions": bool(validation_conditions),
            "warning": (
                "A hash split of conditions already inspected in v9/v10 is an internal "
                "validation sensitivity analysis, not an independent confirmatory replication."
            ),
        },
    }
    (output_dir / "confirmatory_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("[confirmatory-task-spread] Matched sample:")
    print(
        decisions.groupby("set", as_index=False)
        .agg(
            decisions=("decision_id", "nunique"),
            items=("item", "nunique"),
            graphs=("graph_key", "nunique"),
            conditions=("analysis_condition", "nunique"),
            accuracy=("planning_decision_correct", "mean"),
            mean_task_spread=("experiment_spread", "mean"),
        )
        .to_string(index=False)
    )
    if not fixed.empty:
        primary = fixed[
            fixed["model"].eq("primary_decision_accuracy_task_spread")
            & fixed["is_primary_term"].eq(True)
        ]
        print("[confirmatory-task-spread] Primary mixed-model effect:")
        print(
            primary[[
                "term", "posterior_mean", "posterior_sd", "odds_ratio",
                "credible_95_low", "credible_95_high", "p_normal_approx",
            ]].to_string(index=False)
            if not primary.empty else "Primary model did not fit."
        )
    increments = validation[validation.get("model", pd.Series(dtype=str)).eq("task_spread_increment")]
    if not increments.empty:
        print("[confirmatory-task-spread] Held-out task-spread increments (negative log-loss/Brier is better):")
        print(increments[["task", "log_loss", "brier_score", "accuracy", "roc_auc"]].to_string(index=False))
    print(f"[confirmatory-task-spread] Results written to {output_dir}")


if __name__ == "__main__":
    main()
