from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


OUTCOME = "planning_decision_correct"
FOCAL = "z_task_context_spread"
PEOPLE_INDICATOR = "is_people"
FOCAL_PEOPLE_INTERACTION = "z_task_context_spread_x_people"
SHIFT_SPREAD_INTERACTION = "z_shift_x_generic_spread"

DEFAULT_CONTROLS = (
    "z_origin_degree",
    "z_origin_is_reward",
    "z_decision_index",
    "z_total_rewards",
    "z_prior_path_nodes",
    "z_input_context_words",
)

# Four blocks requested for the 2^4 decomposition.
BLOCKS: dict[str, tuple[str, ...]] = {
    "energy": ("z_energy_distance",),
    "knn": ("z_knn_mixing",),
    "relative_shift": ("z_relative_shift",),
    "shift_spread": (
        "z_generic_spread",
        "z_centroid_shift",
        SHIFT_SPREAD_INTERACTION,
    ),
}

INTERACTION_PANELS: dict[str, tuple[str, ...]] = {
    "task_spread_only": (),
    "energy": ("z_energy_distance",),
    "knn": ("z_knn_mixing",),
    "energy_knn": ("z_energy_distance", "z_knn_mixing"),
}

ITEM_CV_PANELS: dict[str, tuple[str, ...]] = {
    "energy": ("z_energy_distance",),
    "knn": ("z_knn_mixing",),
    "energy_knn": ("z_energy_distance", "z_knn_mixing"),
    "full_core_geometry": tuple(dict.fromkeys(term for block in BLOCKS.values() for term in block)),
}


@dataclass(frozen=True)
class DecompositionSpec:
    subset: str
    blocks: tuple[str, ...]

    @property
    def model_id(self) -> str:
        label = "+".join(self.blocks) if self.blocks else "none"
        return f"decomposition::{self.subset}::{label}"


@dataclass(frozen=True)
class InteractionSpec:
    panel: str

    @property
    def model_id(self) -> str:
        return f"set_interaction::{self.panel}"


def _normal_p(value: float) -> float:
    return float(2.0 * norm.sf(abs(float(value))))


def _safe_exp(value: float) -> float:
    return float(math.exp(np.clip(float(value), -700.0, 700.0)))


def _present_controls(data: pd.DataFrame) -> list[str]:
    retained: list[str] = []
    for column in DEFAULT_CONTROLS:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        if values.notna().sum() >= 2 and values.nunique(dropna=True) >= 2:
            sd = float(values.std(ddof=0))
            if np.isfinite(sd) and sd > 1e-12:
                retained.append(column)
    return retained


def _materialise_derived(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    frame["set"] = frame["set"].astype(str)
    frame["item"] = frame["item"].astype(str)
    frame["item_key"] = frame["set"] + "::" + frame["item"]
    frame[PEOPLE_INDICATOR] = frame["set"].eq("people").astype(float)
    frame[FOCAL_PEOPLE_INTERACTION] = (
        pd.to_numeric(frame[FOCAL], errors="coerce")
        * frame[PEOPLE_INDICATOR]
    )
    if SHIFT_SPREAD_INTERACTION not in frame:
        frame[SHIFT_SPREAD_INTERACTION] = (
            pd.to_numeric(frame["z_centroid_shift"], errors="coerce")
            * pd.to_numeric(frame["z_generic_spread"], errors="coerce")
        )
    for geometry in ("z_energy_distance", "z_knn_mixing"):
        frame[f"{geometry}_x_people"] = (
            pd.to_numeric(frame[geometry], errors="coerce")
            * frame[PEOPLE_INDICATOR]
        )
    return frame


def _required_columns() -> set[str]:
    required = {
        OUTCOME,
        FOCAL,
        "set",
        "item",
        "item_key",
        "graph_key",
        "analysis_condition",
        "z_energy_distance",
        "z_knn_mixing",
        "z_relative_shift",
        "z_generic_spread",
        "z_centroid_shift",
        SHIFT_SPREAD_INTERACTION,
    }
    return required


def _block_terms(blocks: Sequence[str]) -> list[str]:
    terms: list[str] = []
    for block in blocks:
        if block not in BLOCKS:
            raise ValueError(f"Unknown geometry block: {block}")
        terms.extend(BLOCKS[block])
    return list(dict.fromkeys(terms))


def _decomposition_formula(data: pd.DataFrame, subset: str, blocks: Sequence[str]) -> str:
    terms = [FOCAL, *_block_terms(blocks), *_present_controls(data)]
    if subset == "pooled":
        terms.append("C(set)")
    return f"{OUTCOME} ~ " + " + ".join(terms)


def _interaction_formula(data: pd.DataFrame, panel: str) -> str:
    geometry = INTERACTION_PANELS[panel]
    terms = [FOCAL, PEOPLE_INDICATOR, FOCAL_PEOPLE_INTERACTION]
    for term in geometry:
        terms.extend([term, f"{term}_x_people"])
    terms.extend(_present_controls(data))
    return f"{OUTCOME} ~ " + " + ".join(terms)


def _fit_glmm(formula: str, data: pd.DataFrame, model_id: str, subset: str, family: str) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    required = [OUTCOME, "item_key", "graph_key", "analysis_condition"]
    work = data.dropna(subset=required).copy()
    if len(work) < 30 or work[OUTCOME].nunique() < 2:
        return ({
            "model_id": model_id,
            "family": family,
            "subset": subset,
            "status": "insufficient_data",
            "n_rows": int(len(work)),
            "formula": formula,
        }, [], [])
    vc = {
        "item": "0 + C(item_key)",
        "graph": "0 + C(graph_key)",
        "condition": "0 + C(analysis_condition)",
    }
    try:
        model = BinomialBayesMixedGLM.from_formula(formula, vc, work, vcp_p=1, fe_p=2)
        result = model.fit_vb()
    except Exception as exc:
        return ({
            "model_id": model_id,
            "family": family,
            "subset": subset,
            "status": f"fit_error:{type(exc).__name__}",
            "error": str(exc),
            "n_rows": int(len(work)),
            "formula": formula,
        }, [], [])

    fixed_rows: list[dict[str, object]] = []
    for term, estimate, sd in zip(model.exog_names, result.fe_mean, result.fe_sd):
        estimate = float(estimate)
        sd = float(sd)
        zvalue = estimate / sd if sd > 0 else np.nan
        fixed_rows.append({
            "model_id": model_id,
            "family": family,
            "subset": subset,
            "term": term,
            "posterior_mean": estimate,
            "posterior_sd": sd,
            "credible_95_low": estimate - 1.96 * sd,
            "credible_95_high": estimate + 1.96 * sd,
            "odds_ratio": _safe_exp(estimate),
            "odds_ratio_95_low": _safe_exp(estimate - 1.96 * sd),
            "odds_ratio_95_high": _safe_exp(estimate + 1.96 * sd),
            "p_normal_approx": _normal_p(zvalue) if np.isfinite(zvalue) else np.nan,
            "is_task_spread": term == FOCAL,
        })
    variance_rows = [{
        "model_id": model_id,
        "family": family,
        "subset": subset,
        "random_effect": name,
        "posterior_log_sd_mean": float(mean),
        "posterior_log_sd_sd": float(sd),
        "random_intercept_sd": _safe_exp(float(mean)),
    } for name, mean, sd in zip(model.vcp_names, result.vcp_mean, result.vcp_sd)]
    optim = getattr(result, "optim_retvals", {}) or {}
    summary = {
        "model_id": model_id,
        "family": family,
        "subset": subset,
        "status": "ok" if bool(optim.get("success", True)) else "optimisation_warning",
        "n_rows": int(len(work)),
        "n_items": int(work["item_key"].nunique()),
        "n_graphs": int(work["graph_key"].nunique()),
        "n_conditions": int(work["analysis_condition"].nunique()),
        "event_rate": float(pd.to_numeric(work[OUTCOME], errors="coerce").mean()),
        "formula": formula,
        "optim_message": str(optim.get("message", "")),
    }
    return summary, fixed_rows, variance_rows


def _fit_decomposition_payload(payload: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    data = pd.DataFrame(payload["data"])
    spec = DecompositionSpec(subset=str(payload["subset"]), blocks=tuple(payload["blocks"]))
    if spec.subset in {"people", "numbers"}:
        data = data[data["set"].astype(str).eq(spec.subset)].copy()
    formula = _decomposition_formula(data, spec.subset, spec.blocks)
    summary, fixed, variance = _fit_glmm(formula, data, spec.model_id, spec.subset, "decomposition")
    summary["blocks"] = ",".join(spec.blocks)
    summary["block_count"] = len(spec.blocks)
    for row in fixed:
        row["blocks"] = ",".join(spec.blocks)
        row["block_count"] = len(spec.blocks)
    for row in variance:
        row["blocks"] = ",".join(spec.blocks)
        row["block_count"] = len(spec.blocks)
    return summary, fixed, variance


def _fit_interaction_payload(payload: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    data = pd.DataFrame(payload["data"])
    panel = str(payload["panel"])
    spec = InteractionSpec(panel)
    formula = _interaction_formula(data, panel)
    summary, fixed, variance = _fit_glmm(formula, data, spec.model_id, "pooled", "set_interaction")
    summary["panel"] = panel
    for row in fixed:
        row["panel"] = panel
    for row in variance:
        row["panel"] = panel
    return summary, fixed, variance


def _run_parallel(data: pd.DataFrame, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    block_names = tuple(BLOCKS)
    decomposition_specs = [
        DecompositionSpec(subset, tuple(combo))
        for subset in ("pooled", "people", "numbers")
        for size in range(len(block_names) + 1)
        for combo in itertools.combinations(block_names, size)
    ]
    payloads: list[tuple[str, dict[str, object]]] = []
    serialised = data.to_dict(orient="list")
    for spec in decomposition_specs:
        payloads.append(("decomposition", {
            "data": serialised,
            "subset": spec.subset,
            "blocks": list(spec.blocks),
        }))
    for panel in INTERACTION_PANELS:
        payloads.append(("interaction", {"data": serialised, "panel": panel}))

    workers = (os.cpu_count() or 1) if jobs == -1 else max(1, int(jobs))
    workers = min(workers, len(payloads))
    results: list[tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]] = []
    if workers == 1:
        for kind, payload in payloads:
            results.append(_fit_decomposition_payload(payload) if kind == "decomposition" else _fit_interaction_payload(payload))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = []
            for kind, payload in payloads:
                fn = _fit_decomposition_payload if kind == "decomposition" else _fit_interaction_payload
                futures.append(executor.submit(fn, payload))
            for future in as_completed(futures):
                results.append(future.result())

    models = pd.DataFrame([result[0] for result in results])
    fixed = pd.DataFrame([row for result in results for row in result[1]])
    variance = pd.DataFrame([row for result in results for row in result[2]])
    return models, fixed, variance


def _subset_key(blocks: Iterable[str]) -> frozenset[str]:
    return frozenset(str(block) for block in blocks)


def _extract_decomposition_betas(fixed: pd.DataFrame) -> pd.DataFrame:
    focal = fixed[(fixed["family"].eq("decomposition")) & fixed["term"].eq(FOCAL)].copy()
    if focal.empty:
        return pd.DataFrame()
    focal["block_set"] = focal["blocks"].fillna("").map(
        lambda text: frozenset(filter(None, str(text).split(",")))
    )
    focal["block_label"] = focal["block_set"].map(
        lambda values: "+".join(sorted(values)) if values else "none"
    )
    return focal.sort_values(["subset", "block_count", "block_label"]).reset_index(drop=True)


def _shapley_attribution(decomposition: pd.DataFrame) -> pd.DataFrame:
    if decomposition.empty:
        return pd.DataFrame()
    blocks = tuple(BLOCKS)
    n = len(blocks)
    rows: list[dict[str, object]] = []
    for subset, group in decomposition.groupby("subset"):
        values = {row.block_set: float(row.posterior_mean) for row in group.itertuples()}
        empty = frozenset()
        full = frozenset(blocks)
        if empty not in values or full not in values:
            continue
        total_delta = values[full] - values[empty]
        for block in blocks:
            contribution = 0.0
            marginal_rows: list[dict[str, object]] = []
            others = [candidate for candidate in blocks if candidate != block]
            for size in range(len(others) + 1):
                for combo in itertools.combinations(others, size):
                    before = frozenset(combo)
                    after = frozenset((*combo, block))
                    if before not in values or after not in values:
                        continue
                    weight = (
                        math.factorial(len(before))
                        * math.factorial(n - len(before) - 1)
                        / math.factorial(n)
                    )
                    marginal = values[after] - values[before]
                    contribution += weight * marginal
                    marginal_rows.append({
                        "subset": subset,
                        "block": block,
                        "context_blocks": "+".join(sorted(before)) if before else "none",
                        "context_size": len(before),
                        "weight": weight,
                        "beta_before": values[before],
                        "beta_after": values[after],
                        "marginal_delta_beta": marginal,
                        "weighted_marginal_delta_beta": weight * marginal,
                    })
            rows.append({
                "subset": subset,
                "block": block,
                "primary_beta": values[empty],
                "full_geometry_beta": values[full],
                "total_delta_beta": total_delta,
                "shapley_delta_beta": contribution,
                "share_of_total_delta": contribution / total_delta if abs(total_delta) > 1e-12 else np.nan,
                "direction": "strengthens_negative" if contribution < 0 else "attenuates_negative" if contribution > 0 else "none",
                "marginal_min": min((row["marginal_delta_beta"] for row in marginal_rows), default=np.nan),
                "marginal_median": float(np.median([row["marginal_delta_beta"] for row in marginal_rows])) if marginal_rows else np.nan,
                "marginal_max": max((row["marginal_delta_beta"] for row in marginal_rows), default=np.nan),
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["sum_shapley_within_subset"] = result.groupby("subset")["shapley_delta_beta"].transform("sum")
        result["efficiency_error"] = result["sum_shapley_within_subset"] - result["total_delta_beta"]
    return result.sort_values(["subset", "shapley_delta_beta"]).reset_index(drop=True)


def _shapley_marginals(decomposition: pd.DataFrame) -> pd.DataFrame:
    if decomposition.empty:
        return pd.DataFrame()
    blocks = tuple(BLOCKS)
    n = len(blocks)
    rows: list[dict[str, object]] = []
    for subset, group in decomposition.groupby("subset"):
        values = {row.block_set: float(row.posterior_mean) for row in group.itertuples()}
        for block in blocks:
            others = [candidate for candidate in blocks if candidate != block]
            for size in range(len(others) + 1):
                for combo in itertools.combinations(others, size):
                    before = frozenset(combo)
                    after = frozenset((*combo, block))
                    if before not in values or after not in values:
                        continue
                    weight = (
                        math.factorial(len(before))
                        * math.factorial(n - len(before) - 1)
                        / math.factorial(n)
                    )
                    marginal = values[after] - values[before]
                    rows.append({
                        "subset": subset,
                        "block": block,
                        "context_blocks": "+".join(sorted(before)) if before else "none",
                        "context_size": len(before),
                        "weight": weight,
                        "beta_before": values[before],
                        "beta_after": values[after],
                        "marginal_delta_beta": marginal,
                        "weighted_marginal_delta_beta": weight * marginal,
                    })
    return pd.DataFrame(rows)


def _term_lookup(fixed: pd.DataFrame, model_id: str) -> dict[str, pd.Series]:
    local = fixed[fixed["model_id"].eq(model_id)]
    return {str(row.term): row for row in local.itertuples()}


def _combined_estimate(lookup: dict[str, object], base_term: str, interaction_term: str | None = None) -> dict[str, float]:
    base = lookup.get(base_term)
    if base is None:
        return {"estimate": np.nan, "sd": np.nan, "low": np.nan, "high": np.nan, "odds_ratio": np.nan}
    estimate = float(base.posterior_mean)
    variance = float(base.posterior_sd) ** 2
    if interaction_term:
        interaction = lookup.get(interaction_term)
        if interaction is None:
            return {"estimate": np.nan, "sd": np.nan, "low": np.nan, "high": np.nan, "odds_ratio": np.nan}
        estimate += float(interaction.posterior_mean)
        # BinomialBayesMixedGLM exposes marginal fixed-effect SDs, not the covariance matrix.
        variance += float(interaction.posterior_sd) ** 2
    sd = math.sqrt(max(variance, 0.0))
    return {
        "estimate": estimate,
        "sd": sd,
        "low": estimate - 1.96 * sd,
        "high": estimate + 1.96 * sd,
        "odds_ratio": _safe_exp(estimate),
        "odds_ratio_low": _safe_exp(estimate - 1.96 * sd),
        "odds_ratio_high": _safe_exp(estimate + 1.96 * sd),
    }


def _set_interaction_tables(fixed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    task_rows: list[dict[str, object]] = []
    geometry_rows: list[dict[str, object]] = []
    for panel in INTERACTION_PANELS:
        model_id = f"set_interaction::{panel}"
        lookup = _term_lookup(fixed, model_id)
        numbers = _combined_estimate(lookup, FOCAL)
        people = _combined_estimate(lookup, FOCAL, FOCAL_PEOPLE_INTERACTION)
        interaction = lookup.get(FOCAL_PEOPLE_INTERACTION)
        task_rows.append({
            "panel": panel,
            "model_id": model_id,
            "numbers_task_spread_beta": numbers["estimate"],
            "numbers_task_spread_sd": numbers["sd"],
            "numbers_task_spread_low": numbers["low"],
            "numbers_task_spread_high": numbers["high"],
            "numbers_task_spread_or": numbers["odds_ratio"],
            "people_task_spread_beta": people["estimate"],
            "people_task_spread_sd_approx": people["sd"],
            "people_task_spread_low_approx": people["low"],
            "people_task_spread_high_approx": people["high"],
            "people_task_spread_or": people["odds_ratio"],
            "people_minus_numbers_interaction": float(interaction.posterior_mean) if interaction is not None else np.nan,
            "interaction_sd": float(interaction.posterior_sd) if interaction is not None else np.nan,
            "interaction_low": float(interaction.credible_95_low) if interaction is not None else np.nan,
            "interaction_high": float(interaction.credible_95_high) if interaction is not None else np.nan,
            "interaction_p_normal_approx": float(interaction.p_normal_approx) if interaction is not None else np.nan,
            "note": "People-slope SD uses sqrt(var_base + var_interaction); fixed-effect covariance is unavailable from VB output.",
        })
        for geometry in INTERACTION_PANELS[panel]:
            interaction_term = f"{geometry}_x_people"
            numbers_geometry = _combined_estimate(lookup, geometry)
            people_geometry = _combined_estimate(lookup, geometry, interaction_term)
            geom_interaction = lookup.get(interaction_term)
            geometry_rows.append({
                "panel": panel,
                "geometry_term": geometry,
                "numbers_geometry_beta": numbers_geometry["estimate"],
                "numbers_geometry_sd": numbers_geometry["sd"],
                "numbers_geometry_low": numbers_geometry["low"],
                "numbers_geometry_high": numbers_geometry["high"],
                "people_geometry_beta": people_geometry["estimate"],
                "people_geometry_sd_approx": people_geometry["sd"],
                "people_geometry_low_approx": people_geometry["low"],
                "people_geometry_high_approx": people_geometry["high"],
                "people_minus_numbers_interaction": float(geom_interaction.posterior_mean) if geom_interaction is not None else np.nan,
                "interaction_sd": float(geom_interaction.posterior_sd) if geom_interaction is not None else np.nan,
                "interaction_p_normal_approx": float(geom_interaction.p_normal_approx) if geom_interaction is not None else np.nan,
            })
    return pd.DataFrame(task_rows), pd.DataFrame(geometry_rows)


def _item_level(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    aggregations = {column: (column, "first") for column in columns}
    return data.groupby(["set", "item", "item_key"], as_index=False).agg(**aggregations)


def _standardized_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    retained: list[str] = []
    arrays: list[np.ndarray] = []
    for column in columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().sum() < 3 or values.nunique(dropna=True) < 2:
            continue
        filled = values.fillna(values.median()).to_numpy(dtype=float)
        sd = float(np.std(filled, ddof=0))
        if not np.isfinite(sd) or sd <= 1e-12:
            continue
        arrays.append((filled - float(np.mean(filled))) / sd)
        retained.append(column)
    if not arrays:
        return np.empty((len(frame), 0)), []
    return np.column_stack(arrays), retained


def _vif_rows(frame: pd.DataFrame, columns: Sequence[str], subset: str, model_label: str) -> tuple[list[dict[str, object]], dict[str, object]]:
    matrix, retained = _standardized_matrix(frame, columns)
    rows: list[dict[str, object]] = []
    if matrix.shape[1] == 0:
        return rows, {
            "subset": subset,
            "model_label": model_label,
            "n_items": int(len(frame)),
            "n_features": 0,
            "condition_number": np.nan,
            "max_vif": np.nan,
        }
    singular_values = np.linalg.svd(matrix, full_matrices=False, compute_uv=False)
    condition_number = float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 1e-12 else np.inf
    for index, column in enumerate(retained):
        y = matrix[:, index]
        X = np.delete(matrix, index, axis=1)
        if X.shape[1] == 0:
            r_squared = 0.0
        else:
            model = LinearRegression().fit(X, y)
            r_squared = float(model.score(X, y))
        vif = np.inf if r_squared >= 1 - 1e-12 else float(1.0 / max(1e-12, 1.0 - r_squared))
        rows.append({
            "subset": subset,
            "model_label": model_label,
            "feature": column,
            "n_items": int(len(frame)),
            "r_squared_against_other_features": r_squared,
            "vif": vif,
        })
    summary = {
        "subset": subset,
        "model_label": model_label,
        "n_items": int(len(frame)),
        "n_features": int(len(retained)),
        "condition_number": condition_number,
        "max_vif": float(max(row["vif"] for row in rows)) if rows else np.nan,
        "median_vif": float(np.median([row["vif"] for row in rows])) if rows else np.nan,
    }
    return rows, summary


def _collinearity_diagnostics(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_terms = [FOCAL, *_block_terms(tuple(BLOCKS))]
    item = _item_level(data, all_terms)
    vif_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    for subset in ("pooled", "people", "numbers"):
        local = item if subset == "pooled" else item[item["set"].eq(subset)].copy()
        for size in range(len(BLOCKS) + 1):
            for combo in itertools.combinations(tuple(BLOCKS), size):
                terms = [FOCAL, *_block_terms(combo)]
                if subset == "pooled":
                    local_for_vif = local.copy()
                    local_for_vif[PEOPLE_INDICATOR] = local_for_vif["set"].eq("people").astype(float)
                    terms = [*terms, PEOPLE_INDICATOR]
                else:
                    local_for_vif = local
                label = "+".join(combo) if combo else "none"
                rows, summary = _vif_rows(local_for_vif, terms, subset, label)
                vif_rows.extend(rows)
                summary_rows.append(summary)
        corr_columns = [column for column in all_terms if column in local]
        corr = local[corr_columns].corr(method="pearson", min_periods=3)
        for row_term in corr.index:
            for column_term in corr.columns:
                if row_term >= column_term:
                    continue
                correlation_rows.append({
                    "subset": subset,
                    "feature_1": row_term,
                    "feature_2": column_term,
                    "pearson_correlation": float(corr.loc[row_term, column_term]),
                    "n_items": int(local[[row_term, column_term]].dropna().shape[0]),
                })
    return pd.DataFrame(vif_rows), pd.DataFrame(summary_rows), pd.DataFrame(correlation_rows)


def _hash_fold(value: str, folds: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()
    return int(digest[:16], 16) % folds


def _prediction_pipeline(numeric: Sequence[str], categorical: Sequence[str]) -> Pipeline:
    return Pipeline([
        ("features", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), list(numeric)),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), list(categorical)),
        ])),
        ("logit", LogisticRegression(max_iter=4000, solver="liblinear", C=1.0)),
    ])


def _residualise_training_items(train: pd.DataFrame, test: pd.DataFrame, geometry_terms: Sequence[str]) -> tuple[pd.Series, pd.Series, dict[str, object]]:
    columns = ["item_key", FOCAL, *geometry_terms]
    train_items = train[columns].drop_duplicates("item_key").dropna().copy()
    test_items = test[columns].drop_duplicates("item_key").dropna().copy()
    if len(train_items) < max(5, len(geometry_terms) + 3) or test_items.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), {
            "status": "insufficient_items",
            "n_train_items": int(len(train_items)),
            "n_test_items": int(len(test_items)),
        }
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("linear", LinearRegression()),
    ])
    pipeline.fit(train_items[list(geometry_terms)], train_items[FOCAL])
    train_residual = pd.Series(
        train_items[FOCAL].to_numpy() - pipeline.predict(train_items[list(geometry_terms)]),
        index=train_items["item_key"],
    )
    test_residual = pd.Series(
        test_items[FOCAL].to_numpy() - pipeline.predict(test_items[list(geometry_terms)]),
        index=test_items["item_key"],
    )
    return train_residual, test_residual, {
        "status": "ok",
        "n_train_items": int(len(train_items)),
        "n_test_items": int(len(test_items)),
        "train_r_squared": float(pipeline.score(train_items[list(geometry_terms)], train_items[FOCAL])),
    }


def _item_cv_task(payload: dict[str, object]) -> dict[str, object]:
    data = pd.DataFrame(payload["data"])
    subset = str(payload["subset"])
    panel = str(payload["panel"])
    fold = int(payload["fold"])
    test_items = set(payload["test_items"])
    geometry_terms = list(ITEM_CV_PANELS[panel])
    local = data[data["set"].astype(str).eq(subset)].copy()
    train = local[~local["item_key"].isin(test_items)].copy()
    test = local[local["item_key"].isin(test_items)].copy()
    if train.empty or test.empty or train[OUTCOME].nunique() < 2:
        return {
            "subset": subset,
            "panel": panel,
            "fold": fold,
            "status": "insufficient_data",
            "test_items": ",".join(sorted(test_items)),
            "n_train_rows": int(len(train)),
            "n_test_rows": int(len(test)),
        }
    train_residual, test_residual, residual_meta = _residualise_training_items(train, test, geometry_terms)
    if train_residual.empty or test_residual.empty:
        return {
            "subset": subset,
            "panel": panel,
            "fold": fold,
            "status": residual_meta["status"],
            "test_items": ",".join(sorted(test_items)),
            "n_train_rows": int(len(train)),
            "n_test_rows": int(len(test)),
            **residual_meta,
        }
    train["residual_task_spread"] = train["item_key"].map(train_residual)
    test["residual_task_spread"] = test["item_key"].map(test_residual)
    train = train.dropna(subset=["residual_task_spread"]).copy()
    test = test.dropna(subset=["residual_task_spread"]).copy()
    controls = _present_controls(train)
    categorical = [column for column in ("grid_size", "depth_id", "task_desc_id") if column in train and train[column].nunique(dropna=True) > 1]
    base_numeric = [*controls, *geometry_terms]
    full_numeric = [*base_numeric, "residual_task_spread"]
    predictions: dict[str, np.ndarray] = {}
    for label, numeric in (("base", base_numeric), ("full", full_numeric)):
        predictors = [*numeric, *categorical]
        model = _prediction_pipeline(numeric, categorical)
        model.fit(train[predictors], train[OUTCOME].astype(int))
        predictions[label] = model.predict_proba(test[predictors])[:, 1]
    return {
        "subset": subset,
        "panel": panel,
        "fold": fold,
        "status": "ok",
        "test_items": ",".join(sorted(test_items)),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_train_items": int(train["item_key"].nunique()),
        "n_test_items": int(test["item_key"].nunique()),
        "train_r_squared": residual_meta.get("train_r_squared", np.nan),
        "truth": test[OUTCOME].astype(int).tolist(),
        "base_probability": predictions["base"].tolist(),
        "full_probability": predictions["full"].tolist(),
    }


def _metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(probability, 1e-8, 1 - 1e-8)
    return {
        "log_loss": float(log_loss(truth, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(truth, probability)),
        "accuracy": float(accuracy_score(truth, probability >= 0.5)),
        "roc_auc": float(roc_auc_score(truth, probability)) if len(np.unique(truth)) == 2 else np.nan,
    }


def _item_heldout_validation(data: pd.DataFrame, jobs: int, number_folds: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    payloads: list[dict[str, object]] = []
    serialised = data.to_dict(orient="list")
    people_items = sorted(data.loc[data["set"].eq("people"), "item_key"].unique())
    number_items = sorted(data.loc[data["set"].eq("numbers"), "item_key"].unique())
    people_folds = [(index, [item]) for index, item in enumerate(people_items)]
    # Hash for deterministic ordering, then allocate round-robin so every fold is populated
    # and fold sizes differ by at most one item.
    ordered_numbers = sorted(
        number_items,
        key=lambda item: hashlib.sha256(f"{seed}|{item}".encode()).hexdigest(),
    )
    number_assignment: dict[int, list[str]] = {fold: [] for fold in range(number_folds)}
    for index, item in enumerate(ordered_numbers):
        number_assignment[index % number_folds].append(item)
    number_fold_list = [(fold, items) for fold, items in sorted(number_assignment.items()) if items]
    for subset, folds in (("people", people_folds), ("numbers", number_fold_list)):
        for panel in ITEM_CV_PANELS:
            for fold, test_items in folds:
                payloads.append({
                    "data": serialised,
                    "subset": subset,
                    "panel": panel,
                    "fold": fold,
                    "test_items": test_items,
                })
    workers = (os.cpu_count() or 1) if jobs == -1 else max(1, int(jobs))
    workers = min(workers, len(payloads))
    results: list[dict[str, object]] = []
    if workers == 1:
        results = [_item_cv_task(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_item_cv_task, payload) for payload in payloads]
            for future in as_completed(futures):
                results.append(future.result())

    fold_rows: list[dict[str, object]] = []
    aggregate_rows: list[dict[str, object]] = []
    for result in results:
        row = {key: value for key, value in result.items() if key not in {"truth", "base_probability", "full_probability"}}
        if result.get("status") == "ok":
            truth = np.asarray(result["truth"], dtype=int)
            base = np.asarray(result["base_probability"], dtype=float)
            full = np.asarray(result["full_probability"], dtype=float)
            base_metrics = _metrics(truth, base)
            full_metrics = _metrics(truth, full)
            row.update({f"base_{key}": value for key, value in base_metrics.items()})
            row.update({f"full_{key}": value for key, value in full_metrics.items()})
            row.update({f"delta_{key}": full_metrics[key] - base_metrics[key] for key in base_metrics})
        fold_rows.append(row)

    for (subset, panel), group_results in itertools.groupby(
        sorted([result for result in results if result.get("status") == "ok"], key=lambda row: (row["subset"], row["panel"])),
        key=lambda row: (row["subset"], row["panel"]),
    ):
        group = list(group_results)
        truth = np.concatenate([np.asarray(row["truth"], dtype=int) for row in group])
        base = np.concatenate([np.asarray(row["base_probability"], dtype=float) for row in group])
        full = np.concatenate([np.asarray(row["full_probability"], dtype=float) for row in group])
        base_metrics = _metrics(truth, base)
        full_metrics = _metrics(truth, full)
        aggregate_rows.append({
            "subset": subset,
            "panel": panel,
            "successful_folds": len(group),
            "test_rows": int(len(truth)),
            "median_train_r_squared": float(np.median([row.get("train_r_squared", np.nan) for row in group])),
            **{f"base_{key}": value for key, value in base_metrics.items()},
            **{f"full_{key}": value for key, value in full_metrics.items()},
            **{f"delta_{key}": full_metrics[key] - base_metrics[key] for key in base_metrics},
        })
    return pd.DataFrame(fold_rows), pd.DataFrame(aggregate_rows)


def _reproduction_check(source: Path, decomposition: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    prior_path = source / "multidimensional_task_spread_comparison.csv"
    if not prior_path.exists() or decomposition.empty:
        return pd.DataFrame()
    prior = pd.read_csv(prior_path, low_memory=False)
    mapping = {
        "primary_task_spread": frozenset(),
        "geometry_adjusted": frozenset(BLOCKS),
    }
    for prior_model, block_set in mapping.items():
        previous = prior[(prior["model"].eq(prior_model)) & prior.get("is_task_spread", pd.Series(True, index=prior.index)).astype(bool)]
        current = decomposition[(decomposition["subset"].eq("pooled")) & decomposition["block_set"].eq(block_set)]
        if previous.empty or current.empty:
            continue
        rows.append({
            "prior_model": prior_model,
            "previous_beta": float(previous.iloc[0]["posterior_mean"]),
            "current_beta": float(current.iloc[0]["posterior_mean"]),
            "difference_current_minus_previous": float(current.iloc[0]["posterior_mean"] - previous.iloc[0]["posterior_mean"]),
            "previous_odds_ratio": float(previous.iloc[0]["odds_ratio"]),
            "current_odds_ratio": float(current.iloc[0]["odds_ratio"]),
        })
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Decompose the geometry-adjustment change in task-context spread using four geometry blocks, "
            "explicit semantic-set interactions, collinearity diagnostics, and item-held-out validation."
        )
    )
    parser.add_argument("--multidimensional-dir", type=Path, required=True)
    parser.add_argument("--number-item-folds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--skip-item-validation", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.multidimensional_dir.expanduser().resolve()
    input_path = source / "multidimensional_common_sample.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}")
    data = _materialise_derived(pd.read_csv(input_path, low_memory=False))
    missing = sorted(_required_columns() - set(data.columns))
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    models, fixed, variance = _run_parallel(data, args.jobs)
    decomposition = _extract_decomposition_betas(fixed)
    shapley = _shapley_attribution(decomposition)
    shapley_marginals = _shapley_marginals(decomposition)
    interaction_task, interaction_geometry = _set_interaction_tables(fixed)
    vif, collinearity_summary, correlations = _collinearity_diagnostics(data)
    reproduction = _reproduction_check(source, decomposition)

    if args.skip_item_validation:
        item_cv_folds = pd.DataFrame()
        item_cv_summary = pd.DataFrame()
    else:
        item_cv_folds, item_cv_summary = _item_heldout_validation(
            data, args.jobs, args.number_item_folds, args.seed
        )

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    models.to_csv(output / "geometry_decomposition_model_fits.csv", index=False)
    fixed.to_csv(output / "geometry_decomposition_fixed_effects.csv", index=False)
    variance.to_csv(output / "geometry_decomposition_variance_components.csv", index=False)
    serializable_decomposition = decomposition.copy()
    if not serializable_decomposition.empty:
        serializable_decomposition["block_set"] = serializable_decomposition["block_set"].map(lambda values: ",".join(sorted(values)))
    serializable_decomposition.to_csv(output / "geometry_decomposition_task_spread_coefficients.csv", index=False)
    shapley.to_csv(output / "geometry_decomposition_shapley.csv", index=False)
    shapley_marginals.to_csv(output / "geometry_decomposition_shapley_marginals.csv", index=False)
    interaction_task.to_csv(output / "geometry_set_interaction_task_slopes.csv", index=False)
    interaction_geometry.to_csv(output / "geometry_set_interaction_geometry_slopes.csv", index=False)
    vif.to_csv(output / "geometry_decomposition_vif.csv", index=False)
    collinearity_summary.to_csv(output / "geometry_decomposition_collinearity_summary.csv", index=False)
    correlations.to_csv(output / "geometry_decomposition_correlations.csv", index=False)
    reproduction.to_csv(output / "geometry_decomposition_reproduction_check.csv", index=False)
    item_cv_folds.to_csv(output / "geometry_item_heldout_folds.csv", index=False)
    item_cv_summary.to_csv(output / "geometry_item_heldout_summary.csv", index=False)

    metadata = {
        "analysis_type": "geometry block decomposition and semantic-set heterogeneity follow-up",
        "source_multidimensional_dir": str(source),
        "geometry_blocks": {name: list(terms) for name, terms in BLOCKS.items()},
        "decomposition_models": 3 * (2 ** len(BLOCKS)),
        "interaction_panels": {name: list(terms) for name, terms in INTERACTION_PANELS.items()},
        "shapley_value": "task-spread coefficient; contributions sum to full-geometry beta minus primary beta",
        "item_validation": {
            "people": "leave-one-name-out",
            "numbers": f"deterministic {args.number_item_folds}-fold grouped-by-item",
            "residualisation": "geometry-to-task-spread regression fitted on training items only",
        },
        "important_limitations": [
            "All geometry analyses are observational.",
            "The paired names penalty remains the experimental result.",
            "Combined-slope SDs in set-interaction tables ignore fixed-effect covariance because it is unavailable from the variational-Bayes result.",
            "Item-held-out prediction uses fixed-effect logistic models because random intercepts cannot be estimated for unseen items.",
        ],
    }
    (output / "geometry_decomposition_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[geometry-decomposition] Reproduction check:")
    print(reproduction.to_string(index=False) if not reproduction.empty else "No prior comparison file found.")
    print("[geometry-decomposition] Shapley attribution of task-spread coefficient change:")
    print(shapley[[
        "subset", "block", "primary_beta", "full_geometry_beta", "total_delta_beta",
        "shapley_delta_beta", "share_of_total_delta", "direction", "efficiency_error",
    ]].to_string(index=False))
    print("[geometry-decomposition] Task-spread slopes from explicit set interactions:")
    print(interaction_task.to_string(index=False))
    if not item_cv_summary.empty:
        print("[geometry-decomposition] Item-held-out residual task-spread increments:")
        print(item_cv_summary[[
            "subset", "panel", "successful_folds", "test_rows", "median_train_r_squared",
            "delta_log_loss", "delta_brier_score", "delta_accuracy", "delta_roc_auc",
        ]].to_string(index=False))
    print(f"[geometry-decomposition] Results written to {output}")


if __name__ == "__main__":
    main()
