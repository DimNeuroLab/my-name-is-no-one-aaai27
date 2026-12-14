from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


DEFAULT_CONTROLS = (
    "z_origin_degree",
    "z_origin_is_reward",
    "z_decision_index",
    "z_total_rewards",
    "z_prior_path_nodes",
    "z_input_context_words",
)

CORE_GEOMETRY = (
    "z_energy_distance",
    "z_centroid_shift",
    "z_generic_spread",
    "z_relative_shift",
    "z_knn_mixing",
)

# External geometry dimensions retained for focused, individual follow-ups.
# Identity/count fields, exact complements, and monotonic duplicate transforms are excluded.
EXTERNAL_SUFFIX_ALLOWLIST = (
    "_context_spread",
    "_theme_entropy",
    "_connectedness",
    "_hubness",
)
EXCLUDED_TOKENS = (
    "canonical_item",
    "item_id",
    "n_contexts",
    "theme_entropy_raw",
    "effective_themes",
    "isolation",
)


@dataclass(frozen=True)
class FitSpec:
    model_id: str
    subset: str
    focal_term: str
    geometry_term: str | None = None
    omitted_name: str | None = None


def _normal_p(value: float) -> float:
    return float(2.0 * norm.sf(abs(float(value))))


def _safe_corr(x: pd.Series, y: pd.Series, method: str) -> tuple[float, float, int]:
    frame = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(frame) < 4 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return np.nan, np.nan, int(len(frame))
    if method == "pearson":
        estimate, pvalue = pearsonr(frame["x"], frame["y"])
    else:
        estimate, pvalue = spearmanr(frame["x"], frame["y"])
    return float(estimate), float(pvalue), int(len(frame))


def _present_controls(data: pd.DataFrame) -> list[str]:
    retained: list[str] = []
    for column in DEFAULT_CONTROLS:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        if values.notna().sum() >= 2 and values.nunique(dropna=True) >= 2 and float(values.std(ddof=0)) > 1e-12:
            retained.append(column)
    return retained


def _discover_geometry(data: pd.DataFrame, principal: str, requested: Sequence[str] | None) -> tuple[list[str], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    if requested:
        candidates = list(dict.fromkeys([principal, *requested]))
    else:
        candidates = [column for column in CORE_GEOMETRY if column in data]
        external = [
            column for column in data.columns
            if column.startswith("z_external_")
            and column.endswith(EXTERNAL_SUFFIX_ALLOWLIST)
            and not any(token in column for token in EXCLUDED_TOKENS)
        ]
        candidates.extend(sorted(external))
        candidates = list(dict.fromkeys([principal, *candidates]))

    retained: list[str] = []
    for column in candidates:
        if column not in data:
            rows.append({"geometry_term": column, "status": "missing", "coverage": 0.0, "unique": 0, "sd": np.nan})
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        coverage = float(values.notna().mean())
        unique = int(values.nunique(dropna=True))
        sd = float(values.std(ddof=0)) if values.notna().sum() else np.nan
        if any(token in column for token in EXCLUDED_TOKENS):
            status = "excluded_identifier_or_redundant"
        elif coverage < 0.90:
            status = "low_coverage"
        elif unique < 2 or not np.isfinite(sd) or sd <= 1e-12:
            status = "constant"
        else:
            status = "retained"
            retained.append(column)
        rows.append({"geometry_term": column, "status": status, "coverage": coverage, "unique": unique, "sd": sd})
    if principal not in retained:
        raise ValueError(f"Principal suppressor {principal!r} is not available with usable variation.")
    return retained, pd.DataFrame(rows)


def _formula(data: pd.DataFrame, focal: str, geometry: str | None, include_set: bool) -> str:
    terms = [focal]
    if geometry:
        terms.append(geometry)
    terms.extend(_present_controls(data))
    if include_set and data["set"].nunique() > 1:
        terms.append("C(set)")
    return "planning_decision_correct ~ " + " + ".join(terms)


def _fit_glmm_payload(payload: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    data = pd.DataFrame(payload["data"]).copy()
    spec = FitSpec(**payload["spec"])
    include_set = bool(payload["include_set"])
    formula = _formula(data, spec.focal_term, spec.geometry_term, include_set=include_set)
    vc = {
        "item": "0 + C(item_key)",
        "graph": "0 + C(graph_key)",
        "condition": "0 + C(analysis_condition)",
    }
    required = ["planning_decision_correct", spec.focal_term, "item_key", "graph_key", "analysis_condition"]
    if spec.geometry_term:
        required.append(spec.geometry_term)
    data = data.dropna(subset=required).copy()
    if len(data) < 30 or data["planning_decision_correct"].nunique() < 2:
        return ({
            "model_id": spec.model_id, "subset": spec.subset, "focal_term": spec.focal_term,
            "geometry_term": spec.geometry_term or "", "omitted_name": spec.omitted_name or "",
            "status": "insufficient_data", "n_rows": int(len(data)), "formula": formula,
        }, [], [])
    try:
        model = BinomialBayesMixedGLM.from_formula(formula, vc, data, vcp_p=1, fe_p=2)
        result = model.fit_vb()
    except Exception as exc:
        return ({
            "model_id": spec.model_id, "subset": spec.subset, "focal_term": spec.focal_term,
            "geometry_term": spec.geometry_term or "", "omitted_name": spec.omitted_name or "",
            "status": f"fit_error:{type(exc).__name__}", "error": str(exc),
            "n_rows": int(len(data)), "formula": formula,
        }, [], [])

    fixed: list[dict[str, object]] = []
    for term, estimate, sd in zip(model.exog_names, result.fe_mean, result.fe_sd):
        zvalue = float(estimate / sd) if sd > 0 else np.nan
        fixed.append({
            "model_id": spec.model_id,
            "subset": spec.subset,
            "geometry_term": spec.geometry_term or "",
            "omitted_name": spec.omitted_name or "",
            "term": term,
            "posterior_mean": float(estimate),
            "posterior_sd": float(sd),
            "credible_95_low": float(estimate - 1.96 * sd),
            "credible_95_high": float(estimate + 1.96 * sd),
            "odds_ratio": float(math.exp(estimate)),
            "odds_ratio_95_low": float(math.exp(estimate - 1.96 * sd)),
            "odds_ratio_95_high": float(math.exp(estimate + 1.96 * sd)),
            "p_normal_approx": _normal_p(zvalue) if np.isfinite(zvalue) else np.nan,
            "is_focal": term == spec.focal_term,
            "is_geometry": bool(spec.geometry_term and term == spec.geometry_term),
        })
    variance = [{
        "model_id": spec.model_id,
        "subset": spec.subset,
        "geometry_term": spec.geometry_term or "",
        "omitted_name": spec.omitted_name or "",
        "random_effect": name,
        "random_intercept_sd": float(math.exp(mean)),
        "posterior_log_sd_mean": float(mean),
        "posterior_log_sd_sd": float(sd),
    } for name, mean, sd in zip(model.vcp_names, result.vcp_mean, result.vcp_sd)]
    optim = getattr(result, "optim_retvals", {}) or {}
    summary = {
        "model_id": spec.model_id,
        "subset": spec.subset,
        "focal_term": spec.focal_term,
        "geometry_term": spec.geometry_term or "",
        "omitted_name": spec.omitted_name or "",
        "status": "ok" if bool(optim.get("success", True)) else "optimisation_warning",
        "n_rows": int(len(data)),
        "n_items": int(data["item_key"].nunique()),
        "n_graphs": int(data["graph_key"].nunique()),
        "n_conditions": int(data["analysis_condition"].nunique()),
        "event_rate": float(pd.to_numeric(data["planning_decision_correct"], errors="coerce").mean()),
        "formula": formula,
        "optim_message": str(optim.get("message", "")),
    }
    return summary, fixed, variance


def _parallel_fit(data: pd.DataFrame, specs: Sequence[FitSpec], jobs: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    payloads: list[dict[str, object]] = []
    for spec in specs:
        subset = data.copy()
        include_set = True
        if spec.subset in {"people", "numbers"}:
            subset = subset[subset["set"].astype(str).eq(spec.subset)].copy()
            include_set = False
        if spec.omitted_name:
            subset = subset[~(
                subset["set"].astype(str).eq("people")
                & subset["item"].astype(str).eq(spec.omitted_name)
            )].copy()
        payloads.append({"data": subset.to_dict(orient="list"), "spec": spec.__dict__, "include_set": include_set})

    workers = (os.cpu_count() or 1) if jobs == -1 else max(1, int(jobs))
    results: list[tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]] = []
    if workers == 1:
        results = [_fit_glmm_payload(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as executor:
            futures = [executor.submit(_fit_glmm_payload, payload) for payload in payloads]
            for future in as_completed(futures):
                results.append(future.result())
    models = pd.DataFrame([result[0] for result in results])
    fixed = pd.DataFrame([row for result in results for row in result[1]])
    variance = pd.DataFrame([row for result in results for row in result[2]])
    return models, fixed, variance


def _coefficient_change(fixed: pd.DataFrame, principal: str, geometries: Sequence[str]) -> pd.DataFrame:
    baseline = fixed[
        fixed["model_id"].eq("primary_pooled") & fixed["term"].eq("z_task_context_spread")
    ]
    if baseline.empty:
        return pd.DataFrame()
    beta0 = float(baseline.iloc[0]["posterior_mean"])
    rows: list[dict[str, object]] = []
    for geometry in geometries:
        model_id = f"adjusted_pooled::{geometry}"
        focal = fixed[(fixed["model_id"].eq(model_id)) & fixed["term"].eq("z_task_context_spread")]
        geom = fixed[(fixed["model_id"].eq(model_id)) & fixed["term"].eq(geometry)]
        if focal.empty:
            continue
        beta1 = float(focal.iloc[0]["posterior_mean"])
        delta = beta1 - beta0
        rows.append({
            "geometry_term": geometry,
            "principal_suppressor": geometry == principal,
            "beta_task_spread_primary": beta0,
            "beta_task_spread_adjusted": beta1,
            "delta_beta": delta,
            "absolute_beta_change": abs(beta1) - abs(beta0),
            "magnitude_ratio": abs(beta1) / abs(beta0) if abs(beta0) > 1e-12 else np.nan,
            "same_direction": bool(np.sign(beta1) == np.sign(beta0)),
            "suppression_consistent": bool(np.sign(beta1) == np.sign(beta0) and abs(beta1) > abs(beta0)),
            "task_spread_sd_adjusted": float(focal.iloc[0]["posterior_sd"]),
            "task_spread_or_adjusted": float(focal.iloc[0]["odds_ratio"]),
            "task_spread_or_low": float(focal.iloc[0]["odds_ratio_95_low"]),
            "task_spread_or_high": float(focal.iloc[0]["odds_ratio_95_high"]),
            "geometry_beta_correctness": float(geom.iloc[0]["posterior_mean"]) if not geom.empty else np.nan,
            "geometry_sd_correctness": float(geom.iloc[0]["posterior_sd"]) if not geom.empty else np.nan,
            "geometry_or_correctness": float(geom.iloc[0]["odds_ratio"]) if not geom.empty else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["principal_suppressor", "absolute_beta_change"], ascending=[False, False])


def _geometry_associations(data: pd.DataFrame, geometries: Sequence[str], fixed: pd.DataFrame) -> pd.DataFrame:
    item = data.groupby(["set", "item", "item_key"], as_index=False).agg(
        decision_accuracy=("planning_decision_correct", "mean"),
        task_context_spread=("z_task_context_spread", "first"),
        **{geometry: (geometry, "first") for geometry in geometries},
    )
    rows: list[dict[str, object]] = []
    for geometry in geometries:
        for subset in ["pooled", "people", "numbers"]:
            local = item if subset == "pooled" else item[item["set"].eq(subset)]
            for target, target_column in [
                ("task_context_spread", "task_context_spread"),
                ("item_decision_accuracy", "decision_accuracy"),
            ]:
                for method in ["pearson", "spearman"]:
                    estimate, pvalue, n = _safe_corr(local[geometry], local[target_column], method)
                    rows.append({
                        "geometry_term": geometry,
                        "subset": subset,
                        "target": target,
                        "method": method,
                        "estimate": estimate,
                        "p_value": pvalue,
                        "n_items": n,
                    })
        geom_only = fixed[(fixed["model_id"].eq(f"geometry_only_pooled::{geometry}")) & fixed["term"].eq(geometry)]
        if not geom_only.empty:
            rows.append({
                "geometry_term": geometry,
                "subset": "pooled",
                "target": "decision_correctness_glmm",
                "method": "binomial_mixed_model",
                "estimate": float(geom_only.iloc[0]["posterior_mean"]),
                "p_value": float(geom_only.iloc[0]["p_normal_approx"]),
                "n_items": int(item["item_key"].nunique()),
                "odds_ratio": float(geom_only.iloc[0]["odds_ratio"]),
                "interval_low": float(geom_only.iloc[0]["odds_ratio_95_low"]),
                "interval_high": float(geom_only.iloc[0]["odds_ratio_95_high"]),
            })
    return pd.DataFrame(rows)


def _hash_split(values: Iterable[str], fraction: float, seed: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for value in sorted({str(v) for v in values}):
        digest = hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()
        score = int(digest[:16], 16) / float(16**16 - 1)
        rows.append({"key": value, "score": score, "split": "validation" if score < fraction else "development"})
    result = pd.DataFrame(rows)
    if len(result) >= 2:
        if not result["split"].eq("validation").any():
            result.loc[result["score"].idxmin(), "split"] = "validation"
        if not result["split"].eq("development").any():
            result.loc[result["score"].idxmax(), "split"] = "development"
    return result


def _load_condition_split(multidimensional_dir: Path, explicit: Path | None) -> pd.DataFrame:
    if explicit:
        return pd.read_csv(explicit.expanduser().resolve(), low_memory=False)
    metadata_path = multidimensional_dir / "multidimensional_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        source = Path(metadata.get("source_confirmatory_dir", ""))
        candidate = source / "confirmatory_condition_split.csv"
        if candidate.exists():
            return pd.read_csv(candidate, low_memory=False)
    raise FileNotFoundError("Could not locate confirmatory_condition_split.csv; pass --condition-split.")


def _residualise(
    development: pd.DataFrame,
    all_data: pd.DataFrame,
    geometry_terms: Sequence[str],
    subset: str,
) -> tuple[pd.Series, dict[str, object]]:
    dev = development.copy()
    full = all_data.copy()
    if subset in {"people", "numbers"}:
        dev = dev[dev["set"].eq(subset)].copy()
        full = full[full["set"].eq(subset)].copy()
    # Geometry and task spread are item-level; fit one row per item to avoid decision-count weighting.
    columns = ["set", "item_key", "z_task_context_spread", *geometry_terms]
    dev_items = dev[columns].drop_duplicates("item_key").dropna().copy()
    full_items = full[columns].drop_duplicates("item_key").dropna().copy()
    if len(dev_items) < max(6, len(geometry_terms) + 3):
        return pd.Series(dtype=float), {"status": "insufficient_development_items", "n_development_items": len(dev_items)}
    Xdev = dev_items[list(geometry_terms)].copy()
    Xfull = full_items[list(geometry_terms)].copy()
    if subset == "pooled":
        dev_set = pd.get_dummies(dev_items["set"], prefix="set", drop_first=True, dtype=float)
        full_set = pd.get_dummies(full_items["set"], prefix="set", drop_first=True, dtype=float)
        full_set = full_set.reindex(columns=dev_set.columns, fill_value=0.0)
        Xdev = pd.concat([Xdev.reset_index(drop=True), dev_set.reset_index(drop=True)], axis=1)
        Xfull = pd.concat([Xfull.reset_index(drop=True), full_set.reset_index(drop=True)], axis=1)
    model = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("linear", LinearRegression())])
    model.fit(Xdev, dev_items["z_task_context_spread"])
    predicted = model.predict(Xfull)
    residual = pd.Series(full_items["z_task_context_spread"].to_numpy() - predicted, index=full_items["item_key"])
    linear = model.named_steps["linear"]
    return residual, {
        "status": "ok",
        "n_development_items": int(len(dev_items)),
        "n_scored_items": int(len(full_items)),
        "geometry_terms": ",".join(geometry_terms),
        "development_r_squared": float(model.score(Xdev, dev_items["z_task_context_spread"])),
        "linear_intercept": float(linear.intercept_),
        "linear_coefficients": json.dumps({name: float(value) for name, value in zip(Xdev.columns, linear.coef_)}),
    }


def _predictive_pipeline(numeric: Sequence[str], categorical: Sequence[str]) -> Pipeline:
    return Pipeline([
        ("transform", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), list(numeric)),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), list(categorical)),
        ])),
        ("logit", LogisticRegression(max_iter=4000, solver="liblinear")),
    ])


def _prediction_metrics(y: pd.Series, p: np.ndarray) -> dict[str, float]:
    truth = pd.to_numeric(y, errors="coerce").astype(int).to_numpy()
    probability = np.clip(p, 1e-8, 1 - 1e-8)
    return {
        "log_loss": float(log_loss(truth, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(truth, probability)),
        "accuracy": float(accuracy_score(truth, probability >= 0.5)),
        "roc_auc": float(roc_auc_score(truth, probability)) if len(np.unique(truth)) == 2 else np.nan,
    }


def _orthogonal_holdout(
    data: pd.DataFrame,
    split_type: str,
    split: pd.DataFrame,
    geometry_terms: Sequence[str],
    subset: str,
) -> list[dict[str, object]]:
    work = data.copy()
    if subset in {"people", "numbers"}:
        work = work[work["set"].eq(subset)].copy()
    if split_type == "condition":
        local_split = split.rename(columns={"analysis_condition": "key"})[["key", "split"]]
        work = work.merge(local_split, left_on="analysis_condition", right_on="key", how="inner")
    else:
        work = work.merge(split[["key", "split"]], left_on="graph_key", right_on="key", how="inner")
    development = work[work["split"].eq("development")].copy()
    validation = work[work["split"].eq("validation")].copy()
    residual, residual_meta = _residualise(development, work, geometry_terms, subset="pooled" if subset == "pooled" else subset)
    if residual.empty:
        return [{"split_type": split_type, "subset": subset, "geometry_terms": ",".join(geometry_terms), **residual_meta}]
    work["residual_task_spread"] = work["item_key"].map(residual)
    development = work[work["split"].eq("development")].dropna(subset=["residual_task_spread"]).copy()
    validation = work[work["split"].eq("validation")].dropna(subset=["residual_task_spread"]).copy()
    controls = [column for column in _present_controls(work) if column in work]
    categorical = [column for column in ["set", "grid_size", "depth_id", "task_desc_id"] if column in work and work[column].nunique() > 1]
    baseline_numeric = [*geometry_terms, *controls]
    full_numeric = ["residual_task_spread", *baseline_numeric]
    rows: list[dict[str, object]] = []
    probabilities: dict[str, np.ndarray] = {}
    coefficients: dict[str, float] = {}
    for label, numeric in [("geometry_only", baseline_numeric), ("geometry_plus_residual_task_spread", full_numeric)]:
        predictors = [*numeric, *categorical]
        model = _predictive_pipeline(numeric, categorical)
        model.fit(development[predictors], development["planning_decision_correct"].astype(int))
        probabilities[label] = model.predict_proba(validation[predictors])[:, 1]
        if label == "geometry_plus_residual_task_spread":
            names = model.named_steps["transform"].get_feature_names_out()
            coef = model.named_steps["logit"].coef_[0]
            match = [float(value) for name, value in zip(names, coef) if name.endswith("residual_task_spread")]
            coefficients[label] = match[0] if match else np.nan
        rows.append({
            "split_type": split_type,
            "subset": subset,
            "geometry_terms": ",".join(geometry_terms),
            "model": label,
            "status": "ok",
            "development_rows": int(len(development)),
            "validation_rows": int(len(validation)),
            "development_items": int(development["item_key"].nunique()),
            "validation_items": int(validation["item_key"].nunique()),
            "development_conditions": int(development["analysis_condition"].nunique()),
            "validation_conditions": int(validation["analysis_condition"].nunique()),
            "development_graphs": int(development["graph_key"].nunique()),
            "validation_graphs": int(validation["graph_key"].nunique()),
            "residual_task_spread_coefficient": coefficients.get(label, np.nan),
            **residual_meta,
            **_prediction_metrics(validation["planning_decision_correct"], probabilities[label]),
        })
    base = _prediction_metrics(validation["planning_decision_correct"], probabilities["geometry_only"])
    full = _prediction_metrics(validation["planning_decision_correct"], probabilities["geometry_plus_residual_task_spread"])
    rows.append({
        "split_type": split_type,
        "subset": subset,
        "geometry_terms": ",".join(geometry_terms),
        "model": "residual_task_spread_increment",
        "status": "ok",
        "development_rows": int(len(development)),
        "validation_rows": int(len(validation)),
        "residual_task_spread_coefficient": coefficients.get("geometry_plus_residual_task_spread", np.nan),
        **residual_meta,
        "log_loss": full["log_loss"] - base["log_loss"],
        "brier_score": full["brier_score"] - base["brier_score"],
        "accuracy": full["accuracy"] - base["accuracy"],
        "roc_auc": full["roc_auc"] - base["roc_auc"] if np.isfinite(full["roc_auc"]) and np.isfinite(base["roc_auc"]) else np.nan,
    })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Focused suppression follow-up for task-context spread and representation geometry.")
    parser.add_argument("--multidimensional-dir", type=Path, required=True)
    parser.add_argument("--condition-split", type=Path)
    parser.add_argument("--principal-suppressor", default="z_energy_distance")
    parser.add_argument("--geometry-terms", nargs="*")
    parser.add_argument("--graph-holdout-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.multidimensional_dir.expanduser().resolve()
    data = pd.read_csv(source / "multidimensional_common_sample.csv", low_memory=False)
    data["set"] = data["set"].astype(str)
    data["item"] = data["item"].astype(str)
    data["item_key"] = data["set"] + "::" + data["item"]
    geometries, feature_audit = _discover_geometry(data, args.principal_suppressor, args.geometry_terms)

    specs: list[FitSpec] = [FitSpec("primary_pooled", "pooled", "z_task_context_spread")]
    for geometry in geometries:
        specs.extend([
            FitSpec(f"adjusted_pooled::{geometry}", "pooled", "z_task_context_spread", geometry),
            FitSpec(f"geometry_only_pooled::{geometry}", "pooled", geometry),
        ])
    for subset in ["people", "numbers"]:
        specs.extend([
            FitSpec(f"primary_{subset}", subset, "z_task_context_spread"),
            FitSpec(f"principal_adjusted_{subset}", subset, "z_task_context_spread", args.principal_suppressor),
        ])
    people_names = sorted(data.loc[data["set"].eq("people"), "item"].unique())
    for name in people_names:
        specs.extend([
            FitSpec(f"loo_primary::{name}", "pooled", "z_task_context_spread", omitted_name=name),
            FitSpec(f"loo_principal_adjusted::{name}", "pooled", "z_task_context_spread", args.principal_suppressor, omitted_name=name),
            FitSpec(f"loo_people_primary::{name}", "people", "z_task_context_spread", omitted_name=name),
            FitSpec(f"loo_people_principal_adjusted::{name}", "people", "z_task_context_spread", args.principal_suppressor, omitted_name=name),
        ])

    models, fixed, variance = _parallel_fit(data, specs, jobs=args.jobs)
    coefficient_change = _coefficient_change(fixed, args.principal_suppressor, geometries)
    associations = _geometry_associations(data, geometries, fixed)

    within_rows: list[dict[str, object]] = []
    for subset in ["people", "numbers"]:
        baseline = fixed[(fixed["model_id"].eq(f"primary_{subset}")) & fixed["term"].eq("z_task_context_spread")]
        adjusted = fixed[(fixed["model_id"].eq(f"principal_adjusted_{subset}")) & fixed["term"].eq("z_task_context_spread")]
        geom = fixed[(fixed["model_id"].eq(f"principal_adjusted_{subset}")) & fixed["term"].eq(args.principal_suppressor)]
        if not baseline.empty and not adjusted.empty:
            beta0 = float(baseline.iloc[0]["posterior_mean"])
            beta1 = float(adjusted.iloc[0]["posterior_mean"])
            within_rows.append({
                "subset": subset,
                "principal_suppressor": args.principal_suppressor,
                "beta_task_spread_primary": beta0,
                "beta_task_spread_adjusted": beta1,
                "delta_beta": beta1 - beta0,
                "suppression_consistent": bool(np.sign(beta0) == np.sign(beta1) and abs(beta1) > abs(beta0)),
                "adjusted_odds_ratio": float(adjusted.iloc[0]["odds_ratio"]),
                "adjusted_or_low": float(adjusted.iloc[0]["odds_ratio_95_low"]),
                "adjusted_or_high": float(adjusted.iloc[0]["odds_ratio_95_high"]),
                "geometry_beta_correctness": float(geom.iloc[0]["posterior_mean"]) if not geom.empty else np.nan,
            })
    within = pd.DataFrame(within_rows)

    condition_split = _load_condition_split(source, args.condition_split)
    graph_split = _hash_split(data["graph_key"], args.graph_holdout_fraction, args.seed)
    holdout_rows: list[dict[str, object]] = []
    panels = [("principal", [args.principal_suppressor]), ("geometry_panel", geometries)]
    for panel_name, panel_terms in panels:
        for split_type, split_frame in [("condition", condition_split), ("graph", graph_split)]:
            for subset in ["pooled", "people", "numbers"]:
                result = _orthogonal_holdout(data, split_type, split_frame, panel_terms, subset)
                for row in result:
                    row["geometry_panel"] = panel_name
                holdout_rows.extend(result)
    holdout = pd.DataFrame(holdout_rows)

    loo = fixed[
        fixed["model_id"].str.startswith("loo_", na=False)
        & fixed["term"].eq("z_task_context_spread")
    ].copy()
    full_lookup = {
        "loo_primary": fixed[(fixed["model_id"].eq("primary_pooled")) & fixed["term"].eq("z_task_context_spread")]["posterior_mean"].iloc[0],
        "loo_principal_adjusted": fixed[(fixed["model_id"].eq(f"adjusted_pooled::{args.principal_suppressor}")) & fixed["term"].eq("z_task_context_spread")]["posterior_mean"].iloc[0],
        "loo_people_primary": fixed[(fixed["model_id"].eq("primary_people")) & fixed["term"].eq("z_task_context_spread")]["posterior_mean"].iloc[0],
        "loo_people_principal_adjusted": fixed[(fixed["model_id"].eq("principal_adjusted_people")) & fixed["term"].eq("z_task_context_spread")]["posterior_mean"].iloc[0],
    }
    if not loo.empty:
        loo["loo_family"] = loo["model_id"].str.split("::").str[0]
        loo["full_sample_beta"] = loo["loo_family"].map(full_lookup)
        loo["influence_delta"] = loo["posterior_mean"] - loo["full_sample_beta"]
        loo["absolute_influence"] = loo["influence_delta"].abs()
        loo_summary = loo.groupby("loo_family", as_index=False).agg(
            omitted_names=("omitted_name", "nunique"),
            min_beta=("posterior_mean", "min"),
            median_beta=("posterior_mean", "median"),
            max_beta=("posterior_mean", "max"),
            max_absolute_influence=("absolute_influence", "max"),
            fraction_negative=("posterior_mean", lambda values: float((values < 0).mean())),
            fraction_interval_below_zero=("credible_95_high", lambda values: float((values < 0).mean())),
        )
    else:
        loo_summary = pd.DataFrame()

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    feature_audit.to_csv(output / "suppression_feature_audit.csv", index=False)
    models.to_csv(output / "suppression_model_fits.csv", index=False)
    fixed.to_csv(output / "suppression_fixed_effects.csv", index=False)
    variance.to_csv(output / "suppression_variance_components.csv", index=False)
    coefficient_change.to_csv(output / "suppression_coefficient_change.csv", index=False)
    associations.to_csv(output / "suppression_geometry_associations.csv", index=False)
    within.to_csv(output / "suppression_within_set.csv", index=False)
    holdout.to_csv(output / "suppression_residualized_holdout.csv", index=False)
    graph_split.to_csv(output / "suppression_graph_split.csv", index=False)
    loo.to_csv(output / "suppression_leave_one_name_out.csv", index=False)
    loo_summary.to_csv(output / "suppression_leave_one_name_out_summary.csv", index=False)
    metadata = {
        "analysis_type": "focused observational suppression follow-up",
        "source_multidimensional_dir": str(source),
        "principal_suppressor": args.principal_suppressor,
        "secondary_geometry_terms": [term for term in geometries if term != args.principal_suppressor],
        "task_spread_role": "predeclared focal predictor",
        "causal_status": "observational; does not alter the experimental status of the paired names penalty",
        "residualisation": "geometry-to-task-spread regression fitted on development items only",
        "holdouts": ["existing matched-condition split", "deterministic graph split"],
        "people_items": len(people_names),
        "larger_people_inventory_replication": "not performed; requires new generic-context and behavioural coverage",
        "warning": "Energy distance was selected after inspecting existing outcomes; it can be genuinely predeclared only for new behavioural data.",
    }
    (output / "suppression_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[suppression-followup] Coefficient change after adding each geometry measure:")
    print(coefficient_change[[
        "geometry_term", "principal_suppressor", "beta_task_spread_primary",
        "beta_task_spread_adjusted", "delta_beta", "magnitude_ratio",
        "suppression_consistent", "geometry_beta_correctness",
    ]].to_string(index=False))
    print("[suppression-followup] Within-set principal suppressor:")
    print(within.to_string(index=False))
    increments = holdout[holdout.get("model", pd.Series(dtype=str)).eq("residual_task_spread_increment")]
    if not increments.empty:
        print("[suppression-followup] Development-only residualised task-spread increments:")
        print(increments[[
            "geometry_panel", "split_type", "subset", "development_r_squared",
            "residual_task_spread_coefficient", "log_loss", "brier_score", "accuracy", "roc_auc",
        ]].to_string(index=False))
    print(f"[suppression-followup] Results written to {output}")


if __name__ == "__main__":
    main()
