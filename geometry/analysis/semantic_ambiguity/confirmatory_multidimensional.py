from __future__ import annotations

import argparse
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


# Each canonical predictor can be recovered from several historical column names.
FEATURE_ALIASES: dict[str, tuple[str, ...]] = {
    # Primary task-context predictor.
    "task_context_spread": ("experiment_spread", "task_context_spread"),
    # Previous representation geometry.
    "generic_spread": ("generic_spread",),
    "centroid_shift": ("centroid_shift_cosine_distance", "centroid_shift"),
    "relative_shift": ("relative_shift",),
    "energy_distance": ("cosine_energy_distance", "energy_distance"),
    "knn_mixing": ("cross_domain_knn_mixing", "knn_mixing"),
    "spread_gap": ("generic_minus_task_spread", "spread_gap"),
    # Previous surface and prompt dimensions.
    "label_char_length": ("label_char_length", "mean_label_char_length"),
    "label_unique_char_ratio": ("label_unique_char_ratio", "mean_label_unique_char_ratio"),
    "label_max_edit_similarity": ("label_max_edit_similarity", "mean_label_max_edit_similarity"),
    "label_prompt_occurrences": ("label_prompt_occurrences", "mean_label_prompt_occurrences"),
    "label_first_position_fraction": (
        "label_first_position_fraction", "mean_label_first_position_fraction"
    ),
    "input_context_words": ("input_context_words", "mean_input_context_words", "context_words"),
    "input_context_chars": ("input_context_chars", "mean_input_context_chars", "context_chars"),
    "input_context_estimated_tokens": (
        "input_context_estimated_tokens", "mean_input_context_estimated_tokens"
    ),
    "graph_description_words": ("graph_description_words", "mean_graph_description_words"),
    "task_description_words": ("task_description_words", "mean_task_description_words"),
    # Repetition and unrelated-content dimensions from v10.
    "label_prompt_repetitions": (
        "label_prompt_repetitions", "mean_label_prompt_repetitions"
    ),
    "label_prior_occurrences": (
        "label_prior_occurrences_before_definition",
        "mean_label_prior_occurrences_before_definition",
        "label_prior_occurrences",
    ),
    "label_prior_repetitions": (
        "label_prior_repetitions_before_definition",
        "mean_label_prior_repetitions_before_definition",
        "label_prior_repetitions",
    ),
    "label_repeat_density": (
        "label_repeat_density_per_100_words",
        "mean_label_repeat_density_per_100_words",
        "label_repeat_density",
    ),
    "label_mean_mention_gap": (
        "label_mean_intermention_gap_words",
        "mean_label_mean_intermention_gap_words",
        "label_mean_mention_gap",
    ),
    "label_mention_span": (
        "label_mention_span_words", "mean_label_mention_span_words", "label_mention_span"
    ),
    "label_unrelated_words": (
        "label_unrelated_graph_words", "mean_label_unrelated_graph_words", "label_unrelated_words"
    ),
    "label_unrelated_fraction": (
        "label_unrelated_graph_fraction",
        "mean_label_unrelated_graph_fraction",
        "label_unrelated_fraction",
    ),
    "label_unrelated_prefix_words": (
        "label_unrelated_prefix_words_before_definition",
        "mean_label_unrelated_prefix_words_before_definition",
        "label_unrelated_prefix_words",
    ),
    "label_distractor_prefix_count": (
        "label_distractor_labels_before_definition",
        "mean_label_distractor_labels_before_definition",
        "label_distractor_prefix_count",
    ),
    "prior_path_repetition_count": (
        "prior_path_repetition_count", "mean_prior_path_repetition_count"
    ),
    "prior_path_repetition_fraction": (
        "prior_path_repetition_fraction", "mean_prior_path_repetition_fraction"
    ),
    "prior_focal_visits": ("prior_focal_visits", "mean_prior_focal_visits"),
    "prior_unrelated_path_nodes": (
        "prior_unrelated_path_nodes", "mean_prior_unrelated_path_nodes"
    ),
    "prior_unrelated_path_fraction": (
        "prior_unrelated_path_fraction", "mean_prior_unrelated_path_fraction"
    ),
    # Structural controls retained from v11.1.
    "origin_degree": ("origin_degree",),
    "origin_is_reward": ("origin_is_reward",),
    "decision_index": ("decision_index",),
    "total_rewards": ("total_rewards",),
    "prior_path_nodes": ("prior_path_nodes",),
}

GROUPS: dict[str, tuple[str, ...]] = {
    "base_controls": (
        "origin_degree", "origin_is_reward", "decision_index", "total_rewards",
        "prior_path_nodes", "input_context_words",
    ),
    "geometry": (
        "generic_spread", "centroid_shift", "relative_shift",
        "energy_distance", "knn_mixing",
    ),
    "surface_context": (
        "label_char_length", "label_unique_char_ratio", "label_max_edit_similarity",
        "label_prompt_occurrences", "label_first_position_fraction",
        "input_context_chars", "input_context_estimated_tokens",
        "graph_description_words", "task_description_words",
    ),
    "repetition_unrelated": (
        "label_prompt_repetitions", "label_prior_occurrences", "label_prior_repetitions",
        "label_repeat_density", "label_mean_mention_gap", "label_mention_span",
        "label_unrelated_words", "label_unrelated_fraction",
        "label_unrelated_prefix_words", "label_distractor_prefix_count",
        "prior_path_repetition_count", "prior_path_repetition_fraction",
        "prior_focal_visits", "prior_unrelated_path_nodes",
        "prior_unrelated_path_fraction",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    groups: tuple[str, ...]
    include_external: bool = False
    include_geometry_interaction: bool = False


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("primary_task_spread", ("base_controls",)),
    ModelSpec("geometry_adjusted", ("base_controls", "geometry"), include_geometry_interaction=True),
    ModelSpec("surface_context_adjusted", ("base_controls", "surface_context")),
    ModelSpec("repetition_unrelated_adjusted", ("base_controls", "repetition_unrelated")),
    ModelSpec(
        "fully_adjusted_previous_dimensions",
        ("base_controls", "geometry", "surface_context", "repetition_unrelated"),
        include_geometry_interaction=True,
    ),
    ModelSpec(
        "fully_adjusted_plus_external_metrics",
        ("base_controls", "geometry", "surface_context", "repetition_unrelated"),
        include_external=True,
        include_geometry_interaction=True,
    ),
)


def _normal_p(value: float) -> float:
    return float(2.0 * norm.sf(abs(float(value))))


def _normalise_item(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    if isinstance(value, (int, float, np.integer, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _resolve_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = frame.copy()
    audit: list[dict[str, object]] = []
    for canonical, aliases in FEATURE_ALIASES.items():
        source = next((column for column in aliases if column in data.columns), None)
        if source is None:
            audit.append({
                "canonical_feature": canonical,
                "source_column": "",
                "status": "missing",
                "nonmissing": 0,
                "unique": 0,
                "sd": np.nan,
            })
            continue
        numeric = pd.to_numeric(data[source], errors="coerce")
        data[f"raw_{canonical}"] = numeric
        audit.append({
            "canonical_feature": canonical,
            "source_column": source,
            "status": "resolved",
            "nonmissing": int(numeric.notna().sum()),
            "unique": int(numeric.nunique(dropna=True)),
            "sd": float(numeric.std(ddof=0)) if numeric.notna().sum() else np.nan,
        })
    return data, pd.DataFrame(audit)


def _read_external_metrics(paths: Sequence[Path], labels: Sequence[str] | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not paths:
        return pd.DataFrame(), pd.DataFrame()
    if labels and len(labels) != len(paths):
        raise ValueError("--external-labels must match --external-item-metrics in length.")
    merged: pd.DataFrame | None = None
    audit_rows: list[dict[str, object]] = []
    for index, path in enumerate(paths):
        path = path.expanduser().resolve()
        frame = pd.read_csv(path, low_memory=False)
        required = {"set", "item"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        label = labels[index] if labels else path.stem.replace("item_metrics_", "")
        frame = frame.copy()
        frame["set"] = frame["set"].astype(str)
        frame["item"] = frame["item"].map(_normalise_item)
        metric_columns = [
            column for column in frame.columns
            if column not in {"set", "item"} and pd.to_numeric(frame[column], errors="coerce").notna().any()
        ]
        keep = frame[["set", "item", *metric_columns]].copy()
        rename = {column: f"external_{label}_{column}" for column in metric_columns}
        keep = keep.rename(columns=rename)
        audit_rows.extend({
            "external_label": label,
            "source_file": str(path),
            "source_column": column,
            "merged_column": rename[column],
            "rows": int(len(keep)),
            "items": int(keep[["set", "item"]].drop_duplicates().shape[0]),
        } for column in metric_columns)
        merged = keep if merged is None else merged.merge(keep, on=["set", "item"], how="outer", validate="one_to_one")
    return merged if merged is not None else pd.DataFrame(), pd.DataFrame(audit_rows)


def _eligible_numeric(
    data: pd.DataFrame,
    columns: Iterable[str],
    min_coverage: float,
    min_unique: int = 2,
) -> tuple[list[str], list[dict[str, object]]]:
    retained: list[str] = []
    audit: list[dict[str, object]] = []
    n_rows = max(1, len(data))
    for column in columns:
        if column not in data:
            audit.append({"column": column, "status": "missing"})
            continue
        numeric = pd.to_numeric(data[column], errors="coerce")
        coverage = float(numeric.notna().sum() / n_rows)
        unique = int(numeric.nunique(dropna=True))
        sd = float(numeric.std(ddof=0)) if numeric.notna().sum() else np.nan
        if coverage < min_coverage:
            status = "low_coverage"
        elif unique < min_unique or not np.isfinite(sd) or sd <= 1e-12:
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


def _standardise_common_sample(
    frame: pd.DataFrame,
    raw_columns: Sequence[str],
    outcome: str,
    required_ids: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    data = frame.copy()
    columns = [outcome, *required_ids, *raw_columns]
    data = data.dropna(subset=[column for column in columns if column in data]).copy()
    stats: dict[str, tuple[float, float]] = {}
    for raw in raw_columns:
        values = pd.to_numeric(data[raw], errors="coerce")
        mean = float(values.mean())
        sd = float(values.std(ddof=0))
        zname = raw.replace("raw_", "z_", 1) if raw.startswith("raw_") else f"z_{raw}"
        data[zname] = (values - mean) / sd
        stats[zname] = (mean, sd)
    return data.reset_index(drop=True), stats


def _drop_rank_redundant(data: pd.DataFrame, columns: Sequence[str], tolerance: float = 1e-10) -> tuple[list[str], list[str]]:
    retained: list[str] = []
    dropped: list[str] = []
    current_rank = 0
    for column in columns:
        trial = retained + [column]
        matrix = data[trial].to_numpy(dtype=float)
        rank = int(np.linalg.matrix_rank(matrix, tol=tolerance))
        if rank > current_rank:
            retained.append(column)
            current_rank = rank
        else:
            dropped.append(column)
    return retained, dropped


def _spec_raw_columns(spec: ModelSpec, external_columns: Sequence[str]) -> list[str]:
    canonical: list[str] = ["task_context_spread"]
    for group in spec.groups:
        canonical.extend(GROUPS[group])
    raw = [f"raw_{feature}" for feature in dict.fromkeys(canonical)]
    if spec.include_external:
        raw.extend(external_columns)
    return raw


def _fit_mixed_model(payload: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    data = pd.DataFrame(payload["data"]).copy()
    name = str(payload["name"])
    outcome = str(payload["outcome"])
    z_columns = list(payload["z_columns"])
    include_interaction = bool(payload["include_interaction"])

    if include_interaction and {"z_centroid_shift", "z_generic_spread"}.issubset(data.columns):
        data["z_shift_x_generic_spread"] = data["z_centroid_shift"] * data["z_generic_spread"]
        z_columns.append("z_shift_x_generic_spread")

    z_columns, rank_dropped = _drop_rank_redundant(data, z_columns)
    terms = [*z_columns, "C(set)"]
    formula = f"{outcome} ~ " + " + ".join(terms)
    vc = {
        "item": "0 + C(item_key)",
        "graph": "0 + C(graph_key)",
        "condition": "0 + C(analysis_condition)",
    }
    try:
        model = BinomialBayesMixedGLM.from_formula(formula, vc, data, vcp_p=1, fe_p=2)
        result = model.fit_vb()
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), {
            "model": name,
            "status": f"fit_error:{type(exc).__name__}",
            "error": str(exc),
            "n_rows": int(len(data)),
            "formula": formula,
            "rank_dropped": ",".join(rank_dropped),
        }

    fixed_rows: list[dict[str, object]] = []
    for term, estimate, sd in zip(model.exog_names, result.fe_mean, result.fe_sd):
        zvalue = float(estimate / sd) if sd > 0 else np.nan
        fixed_rows.append({
            "model": name,
            "outcome": outcome,
            "term": term,
            "posterior_mean": float(estimate),
            "posterior_sd": float(sd),
            "credible_95_low": float(estimate - 1.96 * sd),
            "credible_95_high": float(estimate + 1.96 * sd),
            "odds_ratio": float(math.exp(estimate)),
            "odds_ratio_95_low": float(math.exp(estimate - 1.96 * sd)),
            "odds_ratio_95_high": float(math.exp(estimate + 1.96 * sd)),
            "p_normal_approx": _normal_p(zvalue) if np.isfinite(zvalue) else np.nan,
            "is_task_spread": term == "z_task_context_spread",
        })
    variance_rows = [{
        "model": name,
        "outcome": outcome,
        "random_effect": term,
        "posterior_log_sd_mean": float(mean),
        "posterior_log_sd_sd": float(sd),
        "random_intercept_sd": float(math.exp(mean)),
    } for term, mean, sd in zip(model.vcp_names, result.vcp_mean, result.vcp_sd)]
    optim = getattr(result, "optim_retvals", {}) or {}
    summary = {
        "model": name,
        "status": "ok" if bool(optim.get("success", True)) else "optimisation_warning",
        "n_rows": int(len(data)),
        "n_events": int(pd.to_numeric(data[outcome], errors="coerce").sum()),
        "event_rate": float(pd.to_numeric(data[outcome], errors="coerce").mean()),
        "n_items": int(data["item_key"].nunique()),
        "n_graphs": int(data["graph_key"].nunique()),
        "n_conditions": int(data["analysis_condition"].nunique()),
        "formula": formula,
        "n_numeric_terms": len(z_columns),
        "rank_dropped": ",".join(rank_dropped),
        "fit_method": "statsmodels BinomialBayesMixedGLM variational Bayes",
        "optim_message": str(optim.get("message", "")),
    }
    return pd.DataFrame(fixed_rows), pd.DataFrame(variance_rows), summary


def _prediction_pipeline(numeric: Sequence[str], categorical: Sequence[str]) -> Pipeline:
    transformer = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), list(numeric)),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), list(categorical)),
    ])
    return Pipeline([
        ("features", transformer),
        ("model", LogisticRegression(max_iter=4000, solver="liblinear", C=1.0)),
    ])


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(probability, 1e-8, 1 - 1e-8)
    predicted = (probability >= 0.5).astype(int)
    return {
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else np.nan,
    }


def _heldout_for_spec(
    data: pd.DataFrame,
    split: pd.DataFrame,
    spec_name: str,
    z_columns: Sequence[str],
    outcome: str,
) -> list[dict[str, object]]:
    work = data.merge(split[["analysis_condition", "split"]], on="analysis_condition", how="inner")
    train = work[work["split"].eq("development")].copy()
    test = work[work["split"].eq("validation")].copy()
    if len(train) < 20 or len(test) < 10 or train[outcome].nunique() < 2:
        return [{
            "model": spec_name,
            "status": "insufficient_split_data",
            "development_rows": int(len(train)),
            "validation_rows": int(len(test)),
        }]
    categorical = [
        column for column in ("set", "grid_size", "depth_id", "task_desc_id")
        if column in work and work[column].nunique(dropna=True) > 1
    ]
    task = "z_task_context_spread"
    adjusted_without_task = [column for column in z_columns if column != task]
    rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}
    for label, numeric in (
        ("adjusted_without_task_spread", adjusted_without_task),
        ("adjusted_with_task_spread", list(z_columns)),
    ):
        pipeline = _prediction_pipeline(numeric, categorical)
        predictors = [*numeric, *categorical]
        pipeline.fit(train[predictors], train[outcome].astype(int))
        probability = pipeline.predict_proba(test[predictors])[:, 1]
        predictions[label] = probability
        rows.append({
            "model": spec_name,
            "comparison": label,
            "status": "ok",
            "development_rows": int(len(train)),
            "validation_rows": int(len(test)),
            "development_conditions": int(train["analysis_condition"].nunique()),
            "validation_conditions": int(test["analysis_condition"].nunique()),
            **_metrics(test[outcome].astype(int).to_numpy(), probability),
        })
    without = _metrics(test[outcome].astype(int).to_numpy(), predictions["adjusted_without_task_spread"])
    with_task = _metrics(test[outcome].astype(int).to_numpy(), predictions["adjusted_with_task_spread"])
    rows.append({
        "model": spec_name,
        "comparison": "task_spread_increment",
        "status": "ok",
        "development_rows": int(len(train)),
        "validation_rows": int(len(test)),
        "development_conditions": int(train["analysis_condition"].nunique()),
        "validation_conditions": int(test["analysis_condition"].nunique()),
        "log_loss": with_task["log_loss"] - without["log_loss"],
        "brier_score": with_task["brier_score"] - without["brier_score"],
        "accuracy": with_task["accuracy"] - without["accuracy"],
        "roc_auc": with_task["roc_auc"] - without["roc_auc"]
        if np.isfinite(with_task["roc_auc"]) and np.isfinite(without["roc_auc"]) else np.nan,
    })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Restore previous semantic, surface, context, repetition and unrelated-content "
            "dimensions as adjustment sets in the v11.1 confirmatory mixed model."
        )
    )
    parser.add_argument("--confirmatory-dir", type=Path, required=True)
    parser.add_argument("--external-item-metrics", nargs="*", type=Path, default=[])
    parser.add_argument("--external-labels", nargs="*")
    parser.add_argument("--outcome", default="planning_decision_correct")
    parser.add_argument("--min-feature-coverage", type=float, default=0.90)
    parser.add_argument("--graph-description-orders", default="")
    parser.add_argument("--jobs", type=int, default=-1, help="Worker processes; default -1 uses all visible CPU cores.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = args.confirmatory_dir.expanduser().resolve()
    decision_path = source_dir / "confirmatory_decision_level.csv"
    split_path = source_dir / "confirmatory_condition_split.csv"
    if not decision_path.exists():
        raise FileNotFoundError(f"Missing {decision_path}")
    if not split_path.exists():
        raise FileNotFoundError(f"Missing {split_path}")
    data = pd.read_csv(decision_path, low_memory=False)
    split = pd.read_csv(split_path, low_memory=False)
    if args.graph_description_orders:
        allowed = {value.strip() for value in args.graph_description_orders.split(",") if value.strip()}
        data = data[data["graph_description_order"].astype(str).isin(allowed)].copy()
    data["set"] = data["set"].astype(str)
    data["item"] = data["item"].map(_normalise_item)
    data["item_key"] = data["set"] + "::" + data["item"]
    if "graph_key" not in data:
        data["graph_key"] = data["trial_id"].astype(str)
    if args.outcome not in data:
        raise ValueError(f"Outcome {args.outcome!r} is missing from {decision_path}")

    data, alias_audit = _resolve_features(data)
    external, external_audit = _read_external_metrics(args.external_item_metrics, args.external_labels)
    external_columns: list[str] = []
    if not external.empty:
        data = data.merge(external, on=["set", "item"], how="left", validate="many_to_one")
        external_columns = [column for column in external if column not in {"set", "item"}]

    candidate_columns: list[str] = []
    for spec in MODEL_SPECS:
        if spec.include_external and not external_columns:
            continue
        candidate_columns.extend(_spec_raw_columns(spec, external_columns))
    candidate_columns = list(dict.fromkeys(candidate_columns))
    retained_raw, eligibility_audit = _eligible_numeric(
        data, candidate_columns, min_coverage=args.min_feature_coverage
    )
    if "raw_task_context_spread" not in retained_raw:
        raise ValueError("Task-context spread is missing, constant, or below coverage threshold.")

    required_ids = ["set", "item_key", "graph_key", "analysis_condition"]
    common, scaling = _standardise_common_sample(
        data, retained_raw, outcome=args.outcome, required_ids=required_ids
    )
    available_z = {
        raw: raw.replace("raw_", "z_", 1) if raw.startswith("raw_") else f"z_{raw}"
        for raw in retained_raw
    }

    payloads: list[dict[str, object]] = []
    spec_z_columns: dict[str, list[str]] = {}
    skipped_specs: list[dict[str, object]] = []
    for spec in MODEL_SPECS:
        if spec.include_external and not external_columns:
            skipped_specs.append({"model": spec.name, "reason": "no_external_metrics_supplied"})
            continue
        requested = _spec_raw_columns(spec, external_columns)
        z_columns = [available_z[raw] for raw in requested if raw in available_z]
        z_columns = list(dict.fromkeys(z_columns))
        if "z_task_context_spread" not in z_columns:
            skipped_specs.append({"model": spec.name, "reason": "task_spread_not_available"})
            continue
        spec_z_columns[spec.name] = z_columns
        payloads.append({
            "data": common.to_dict(orient="list"),
            "name": spec.name,
            "outcome": args.outcome,
            "z_columns": z_columns,
            "include_interaction": spec.include_geometry_interaction,
        })

    worker_count = (os.cpu_count() or 1) if args.jobs == -1 else max(1, args.jobs)
    fitted: list[tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]] = []
    if worker_count == 1:
        fitted = [_fit_mixed_model(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=min(worker_count, len(payloads))) as executor:
            futures = [executor.submit(_fit_mixed_model, payload) for payload in payloads]
            for future in as_completed(futures):
                fitted.append(future.result())

    fixed = pd.concat([part[0] for part in fitted if not part[0].empty], ignore_index=True) if fitted else pd.DataFrame()
    variance = pd.concat([part[1] for part in fitted if not part[1].empty], ignore_index=True) if fitted else pd.DataFrame()
    summaries = pd.DataFrame([part[2] for part in fitted] + skipped_specs)

    validation_rows: list[dict[str, object]] = []
    for model_name, z_columns in spec_z_columns.items():
        validation_rows.extend(_heldout_for_spec(common, split, model_name, z_columns, args.outcome))
    validation = pd.DataFrame(validation_rows)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    common.to_csv(output_dir / "multidimensional_common_sample.csv", index=False)
    alias_audit.to_csv(output_dir / "multidimensional_alias_audit.csv", index=False)
    pd.DataFrame(eligibility_audit).to_csv(output_dir / "multidimensional_feature_eligibility.csv", index=False)
    external_audit.to_csv(output_dir / "multidimensional_external_metric_audit.csv", index=False)
    fixed.to_csv(output_dir / "multidimensional_glmm_fixed_effects.csv", index=False)
    variance.to_csv(output_dir / "multidimensional_glmm_variance_components.csv", index=False)
    summaries.to_csv(output_dir / "multidimensional_glmm_models.csv", index=False)
    validation.to_csv(output_dir / "multidimensional_holdout_metrics.csv", index=False)
    primary = fixed[fixed.get("is_task_spread", pd.Series(dtype=bool)).eq(True)].copy()
    primary.to_csv(output_dir / "multidimensional_task_spread_comparison.csv", index=False)
    metadata = {
        "source_confirmatory_dir": str(source_dir),
        "outcome": args.outcome,
        "graph_description_orders": args.graph_description_orders,
        "min_feature_coverage": args.min_feature_coverage,
        "external_item_metrics": [str(path.expanduser()) for path in args.external_item_metrics],
        "common_sample_rows": int(len(common)),
        "common_sample_items": int(common["item_key"].nunique()),
        "common_sample_conditions": int(common["analysis_condition"].nunique()),
        "note": (
            "These are prespecified adjustment/sensitivity models. The task-context-spread "
            "coefficient remains the focal term; other coefficients are not a renewed discovery screen."
        ),
        "scaling": {key: {"mean": value[0], "sd": value[1]} for key, value in scaling.items()},
    }
    (output_dir / "multidimensional_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[confirmatory-multidimensional] Common sample:")
    print(common.groupby("set", as_index=False).agg(
        decisions=(args.outcome, "size"),
        items=("item", "nunique"),
        graphs=("graph_key", "nunique"),
        conditions=("analysis_condition", "nunique"),
        outcome_rate=(args.outcome, "mean"),
    ).to_string(index=False))
    if not primary.empty:
        print("[confirmatory-multidimensional] Task-spread effect across adjustment sets:")
        print(primary[[
            "model", "posterior_mean", "posterior_sd", "odds_ratio",
            "odds_ratio_95_low", "odds_ratio_95_high", "p_normal_approx",
        ]].sort_values("model").to_string(index=False))
    increments = validation[validation.get("comparison", pd.Series(dtype=str)).eq("task_spread_increment")]
    if not increments.empty:
        print("[confirmatory-multidimensional] Held-out task-spread increment after adjustment:")
        print(increments[["model", "log_loss", "brier_score", "accuracy", "roc_auc"]].to_string(index=False))
    print(f"[confirmatory-multidimensional] Results written to {output_dir}")


if __name__ == "__main__":
    main()
