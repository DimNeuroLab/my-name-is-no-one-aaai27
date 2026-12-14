from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .metrics import (
    _design_matrix,
    _ols_robust,
    _permuted_outcome,
    _safe_zscore,
)


@dataclass(frozen=True)
class HypothesisSpec:
    hypothesis_id: str
    hypothesis_name: str
    family: str
    terms: tuple[str, ...]
    expected_direction: str
    baseline_extra_terms: tuple[str, ...] = ()


RAW_FEATURES = {
    "z_shift": "centroid_shift_cosine_distance",
    "z_generic_spread": "generic_spread",
    "z_experiment_spread": "experiment_spread",
    "z_relative_shift": "relative_shift",
    "z_energy_distance": "cosine_energy_distance",
    "z_knn_mixing": "cross_domain_knn_mixing",
    "z_spread_gap": "generic_minus_task_spread",
    "z_label_char_length": "mean_label_char_length",
    "z_label_unique_char_ratio": "mean_label_unique_char_ratio",
    "z_label_max_edit_similarity": "mean_label_max_edit_similarity",
    "z_label_prompt_occurrences": "mean_label_prompt_occurrences",
    "z_label_prompt_repetitions": "mean_label_prompt_repetitions",
    "z_label_prior_occurrences": "mean_label_prior_occurrences_before_definition",
    "z_label_prior_repetitions": "mean_label_prior_repetitions_before_definition",
    "z_label_repeat_density": "mean_label_repeat_density_per_100_words",
    "z_label_mean_mention_gap": "mean_label_mean_intermention_gap_words",
    "z_label_mention_span": "mean_label_mention_span_words",
    "z_label_first_position_fraction": "mean_label_first_position_fraction",
    "z_label_prefix_words": "mean_label_prefix_words_before_definition",
    "z_label_local_relevant_fraction": "mean_label_local_relevant_graph_fraction",
    "z_label_unrelated_words": "mean_label_unrelated_graph_words",
    "z_label_unrelated_fraction": "mean_label_unrelated_graph_fraction",
    "z_label_unrelated_prefix_words": "mean_label_unrelated_prefix_words_before_definition",
    "z_label_distractor_prefix_count": "mean_label_distractor_labels_before_definition",
    "z_prior_path_repetitions": "mean_prior_path_repetition_count",
    "z_prior_path_repetition_fraction": "mean_prior_path_repetition_fraction",
    "z_prior_focal_visits": "mean_prior_focal_visits",
    "z_prior_unrelated_path_nodes": "mean_prior_unrelated_path_nodes",
    "z_prior_unrelated_path_fraction": "mean_prior_unrelated_path_fraction",
    "z_context_tokens": "mean_input_context_estimated_tokens",
    "z_context_words": "mean_input_context_words",
    "z_graph_words": "mean_graph_description_words",
}

STRUCTURAL_CONTROL_COLUMNS = (
    "mean_origin_degree",
    "origin_reward_fraction",
    "mean_origin_x",
    "mean_origin_y",
    "mean_decision_index",
    "mean_grid_nodes",
    "mean_depth_id",
    "mean_total_rewards",
)


def _available_terms(data: pd.DataFrame, terms: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for term in terms:
        if term not in data:
            continue
        values = pd.to_numeric(data[term], errors="coerce")
        if values.notna().sum() < 2:
            continue
        if float(values.fillna(values.mean()).std(ddof=0)) <= 1e-12:
            continue
        result.append(term)
    return tuple(result)


def _prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...]]:
    data = frame.copy().reset_index(drop=True)
    for z_name, raw_name in RAW_FEATURES.items():
        if raw_name not in data:
            data[z_name] = np.nan
            continue
        numeric = pd.to_numeric(data[raw_name], errors="coerce")
        # Mean-impute after standardisation. This is used only for optional
        # features that can be structurally missing in one semantic set.
        data[z_name] = _safe_zscore(numeric).fillna(0.0)
    data["z_shift_x_spread"] = data["z_shift"] * data["z_generic_spread"]
    data["z_context_words_sq"] = data["z_context_words"] ** 2

    controls: list[str] = []
    for column in STRUCTURAL_CONTROL_COLUMNS:
        if column not in data:
            continue
        numeric = pd.to_numeric(data[column], errors="coerce")
        if numeric.notna().sum() < 2:
            continue
        term = f"z_{column}"
        data[term] = _safe_zscore(numeric).fillna(0.0)
        if float(data[term].std(ddof=0)) > 1e-12:
            controls.append(term)
    return data, tuple(controls)


def hypothesis_specs(data: pd.DataFrame) -> list[HypothesisSpec]:
    geometry = _available_terms(
        data,
        (
            "z_shift", "z_generic_spread", "z_shift_x_spread",
            "z_energy_distance", "z_knn_mixing", "z_experiment_spread",
        ),
    )
    repetition = _available_terms(
        data,
        (
            "z_label_prompt_repetitions", "z_label_prior_occurrences",
            "z_label_prior_repetitions", "z_label_repeat_density",
            "z_label_mean_mention_gap", "z_label_mention_span",
        ),
    )
    unrelated = _available_terms(
        data,
        (
            "z_label_unrelated_words", "z_label_unrelated_fraction",
            "z_label_unrelated_prefix_words", "z_label_distractor_prefix_count",
        ),
    )
    path_history = _available_terms(
        data,
        (
            "z_prior_path_repetitions", "z_prior_path_repetition_fraction",
            "z_prior_focal_visits", "z_prior_unrelated_path_nodes",
            "z_prior_unrelated_path_fraction",
        ),
    )
    surface = _available_terms(
        data,
        (
            "z_label_char_length", "z_label_unique_char_ratio",
            "z_label_max_edit_similarity", "z_label_prompt_occurrences",
            "z_label_first_position_fraction", "z_label_prefix_words",
            "z_context_words",
        ),
    )
    expanded_prompt = tuple(dict.fromkeys(surface + repetition + unrelated + path_history))
    nuisance = _available_terms(
        data,
        (
            "z_context_words", "z_label_char_length",
            "z_label_max_edit_similarity", "z_label_prompt_occurrences",
            "z_label_first_position_fraction", "z_label_prefix_words",
            "z_label_prior_occurrences", "z_label_unrelated_fraction",
            "z_label_unrelated_prefix_words", "z_prior_unrelated_path_fraction",
        ),
    )
    specs = [
        HypothesisSpec(
            "H01", "Shift × generic-spread buffering", "single_hypothesis",
            _available_terms(data, ("z_shift", "z_generic_spread", "z_shift_x_spread")),
            "shift < 0; interaction > 0",
        ),
        HypothesisSpec(
            "H02", "Relative shift", "single_hypothesis",
            _available_terms(data, ("z_relative_shift",)), "relative shift < 0",
        ),
        HypothesisSpec(
            "H03", "Distributional energy distance", "single_hypothesis",
            _available_terms(data, ("z_energy_distance",)), "energy distance < 0",
        ),
        HypothesisSpec(
            "H04", "Cross-domain neighbourhood overlap", "single_hypothesis",
            _available_terms(data, ("z_knn_mixing",)), "mixing > 0",
        ),
        HypothesisSpec(
            "H05", "Task-context instability", "single_hypothesis",
            _available_terms(data, ("z_experiment_spread",)), "task spread < 0",
        ),
        HypothesisSpec(
            "H06", "Generic-minus-task spread gap", "single_hypothesis",
            _available_terms(data, ("z_spread_gap",)), "two-sided",
        ),
        HypothesisSpec(
            "H07", "Label length", "single_hypothesis",
            _available_terms(data, ("z_label_char_length",)), "label length < 0",
        ),
        HypothesisSpec(
            "H08", "Within-graph label confusability", "single_hypothesis",
            _available_terms(data, ("z_label_max_edit_similarity",)), "similarity < 0",
        ),
        HypothesisSpec(
            "H09", "Prompt exposure and serial position", "single_hypothesis",
            _available_terms(
                data, ("z_label_prompt_occurrences", "z_label_first_position_fraction")
            ),
            "more occurrences > 0; later position < 0",
        ),
        HypothesisSpec(
            "H10", "Input-context length", "single_hypothesis",
            _available_terms(data, ("z_context_words",)), "context length < 0",
        ),
        HypothesisSpec(
            "H10N", "Nonlinear input-context length", "single_hypothesis",
            _available_terms(data, ("z_context_words", "z_context_words_sq")),
            "two-sided curvature",
        ),
        HypothesisSpec(
            "H11", "Joint representation geometry", "joint_model", geometry,
            "joint geometry contribution",
        ),
        HypothesisSpec(
            "H12", "Joint surface and prompt properties", "joint_model", expanded_prompt,
            "joint surface/context contribution",
        ),
        HypothesisSpec(
            "H13", "All candidate properties", "joint_model",
            tuple(dict.fromkeys(geometry + expanded_prompt)), "joint candidate contribution",
        ),
        HypothesisSpec(
            "H14", "Shift × spread adjusted for surface/context", "adjusted_geometry",
            _available_terms(data, ("z_shift", "z_generic_spread", "z_shift_x_spread")),
            "shift < 0; interaction > 0", baseline_extra_terms=nuisance,
        ),
        HypothesisSpec(
            "H15", "Energy distance adjusted for surface/context", "adjusted_geometry",
            _available_terms(data, ("z_energy_distance",)),
            "energy distance < 0", baseline_extra_terms=nuisance,
        ),
        HypothesisSpec(
            "H16", "Focal-label repetition before definition", "single_hypothesis",
            _available_terms(
                data,
                ("z_label_prior_occurrences", "z_label_repeat_density"),
            ),
            "more prior repetition may help familiarity or hurt through interference",
        ),
        HypothesisSpec(
            "H17", "Unrelated prompt-content load", "single_hypothesis",
            _available_terms(
                data,
                ("z_label_unrelated_fraction", "z_label_unrelated_prefix_words"),
            ),
            "more unrelated content < 0",
        ),
        HypothesisSpec(
            "H18", "Interleaved mention spacing", "single_hypothesis",
            _available_terms(
                data,
                ("z_label_mean_mention_gap", "z_label_mention_span"),
            ),
            "larger spacing < 0",
        ),
        HypothesisSpec(
            "H19", "Reconstructed path-history load", "single_hypothesis",
            path_history,
            "more repetition or unrelated prior nodes < 0",
        ),
        HypothesisSpec(
            "H20", "Joint repetition and unrelated content", "joint_model",
            tuple(dict.fromkeys(repetition + unrelated + path_history)),
            "joint cognitive-load contribution",
        ),
        HypothesisSpec(
            "H21", "Geometry adjusted for repetition and unrelated content", "adjusted_geometry",
            _available_terms(data, ("z_shift", "z_generic_spread", "z_shift_x_spread")),
            "shift < 0; interaction > 0", baseline_extra_terms=nuisance,
        ),
    ]
    return [spec for spec in specs if spec.terms]


def _r_squared_precomputed(
    y_values: np.ndarray,
    x_values: np.ndarray,
    x_pinv: np.ndarray,
) -> float:
    fitted = x_values @ (x_pinv @ y_values)
    residual = y_values - fitted
    total = float(np.sum((y_values - np.mean(y_values)) ** 2))
    return 1.0 - float(np.sum(residual**2)) / total if total > 0 else float("nan")


def _permutation_chunk(
    subset: pd.DataFrame,
    outcome: str,
    seed: int,
    count: int,
    cluster_column: str | None,
    order_column: str | None,
    fitted_models: list[dict[str, object]],
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    exceed = np.zeros(len(fitted_models), dtype=np.int64)
    for _ in range(int(count)):
        permuted = _permuted_outcome(
            subset,
            outcome,
            rng,
            within_set=True,
            cluster_column=cluster_column if cluster_column in subset else None,
            order_column=order_column,
        )
        for index, model in enumerate(fitted_models):
            null_baseline = _r_squared_precomputed(
                permuted,
                model["baseline_x"],
                model["baseline_pinv"],
            )
            null_full = _r_squared_precomputed(
                permuted,
                model["x"],
                model["x_pinv"],
            )
            if null_full - null_baseline >= float(model["delta_r2"]):
                exceed[index] += 1
    return exceed


def _parallel_exceedances(
    subset: pd.DataFrame,
    outcome: str,
    fitted_models: list[dict[str, object]],
    permutations: int,
    seed: int,
    jobs: int,
    cluster_column: str | None,
    order_column: str | None,
) -> np.ndarray:
    count = max(0, int(permutations))
    if count == 0 or not fitted_models:
        return np.zeros(len(fitted_models), dtype=np.int64)
    if jobs == 1:
        return _permutation_chunk(
            subset, outcome, seed, count, cluster_column, order_column, fitted_models
        )
    try:
        from joblib import Parallel, delayed, effective_n_jobs
    except Exception:
        return _permutation_chunk(
            subset, outcome, seed, count, cluster_column, order_column, fitted_models
        )
    effective = max(1, effective_n_jobs(jobs))
    chunks = min(count, max(effective, effective * 4))
    sizes = [count // chunks] * chunks
    for index in range(count % chunks):
        sizes[index] += 1
    seeds = np.random.SeedSequence(seed).spawn(chunks)
    results = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_permutation_chunk)(
            subset,
            outcome,
            int(child.generate_state(1, dtype=np.uint32)[0]),
            chunk_size,
            cluster_column,
            order_column,
            fitted_models,
        )
        for child, chunk_size in zip(seeds, sizes)
        if chunk_size > 0
    )
    return np.sum(results, axis=0, dtype=np.int64)


def _benjamini_hochberg(values: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.dropna().astype(float)
    if valid.empty:
        return result
    ordered = valid.sort_values()
    m = len(ordered)
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for reverse_index in range(m - 1, -1, -1):
        rank = reverse_index + 1
        candidate = float(ordered.iloc[reverse_index]) * m / rank
        running = min(running, candidate)
        adjusted[reverse_index] = min(1.0, running)
    result.loc[ordered.index] = adjusted
    return result


def analyse_multiple_hypotheses(
    item_condition: pd.DataFrame,
    fixed_effect_columns: Sequence[str] = ("set", "analysis_condition"),
    cluster_column: str | None = "item_key",
    permutations: int = 5000,
    seed: int = 42,
    jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Test predeclared item-property hypotheses against actual ThinkAhead behaviour.

    Each hypothesis is evaluated as incremental explanatory value beyond the same
    graph-exposure controls and matched-condition fixed effects. Permutations preserve
    item blocks and semantic sets. Model-level permutation p-values are FDR-corrected
    within outcome and hypothesis family.
    """
    required = {
        "set", "item", "item_key", "planning_decision_accuracy",
        "centroid_shift_cosine_distance", "generic_spread", "experiment_spread",
    }
    if item_condition.empty or not required.issubset(item_condition.columns):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    data, structural_controls = _prepare_features(item_condition)
    fixed_effect_columns = tuple(column for column in fixed_effect_columns if column in data)
    outcomes = [
        value for value in (
            "planning_decision_accuracy", "mean_reward_fraction",
            "task_success_rate", "solvability_preservation_rate",
        ) if value in data
    ]
    coefficient_rows: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []

    for outcome_index, outcome in enumerate(outcomes):
        subset = data.dropna(subset=[outcome]).reset_index(drop=True)
        if len(subset) < 8:
            continue
        y = pd.to_numeric(subset[outcome], errors="coerce").to_numpy(dtype=float)
        local_cluster = (
            subset[cluster_column].astype(str).to_numpy()
            if cluster_column and cluster_column in subset
            else None
        )
        order_column = (
            "analysis_condition" if "analysis_condition" in subset
            else ("performance_condition" if "performance_condition" in subset else None)
        )
        fitted_models: list[dict[str, object]] = []
        for spec in hypothesis_specs(subset):
            candidate_terms = _available_terms(subset, spec.terms)
            baseline_extra = _available_terms(subset, spec.baseline_extra_terms)
            if not candidate_terms:
                continue
            baseline_terms = tuple(dict.fromkeys(structural_controls + baseline_extra))
            full_terms = tuple(dict.fromkeys(baseline_terms + candidate_terms))
            baseline_x, _ = _design_matrix(subset, baseline_terms, fixed_effect_columns)
            x, names = _design_matrix(subset, full_terms, fixed_effect_columns)
            baseline_pinv = np.linalg.pinv(baseline_x)
            x_pinv = np.linalg.pinv(x)
            baseline_r2 = _r_squared_precomputed(y, baseline_x, baseline_pinv)
            beta, se, statistic, p_value, ci, diagnostics = _ols_robust(
                y, x, local_cluster
            )
            delta_r2 = float(diagnostics["r_squared"] - baseline_r2)
            fitted_models.append({
                "spec": spec,
                "candidate_terms": candidate_terms,
                "baseline_terms": baseline_terms,
                "baseline_x": baseline_x,
                "baseline_pinv": baseline_pinv,
                "x": x,
                "x_pinv": x_pinv,
                "names": names,
                "beta": beta,
                "se": se,
                "statistic": statistic,
                "p_value": p_value,
                "ci": ci,
                "diagnostics": diagnostics,
                "baseline_r2": baseline_r2,
                "delta_r2": delta_r2,
            })

        exceeds = _parallel_exceedances(
            subset,
            outcome,
            fitted_models,
            permutations=permutations,
            seed=seed + 1009 * outcome_index,
            jobs=jobs,
            cluster_column=cluster_column,
            order_column=order_column,
        )
        for model_index, fitted in enumerate(fitted_models):
            spec: HypothesisSpec = fitted["spec"]
            diagnostics = fitted["diagnostics"]
            permutation_p = (
                (1 + int(exceeds[model_index])) / (int(permutations) + 1)
                if int(permutations) > 0 else np.nan
            )
            model_rows.append({
                "outcome": outcome,
                "hypothesis_id": spec.hypothesis_id,
                "hypothesis_name": spec.hypothesis_name,
                "family": spec.family,
                "expected_direction": spec.expected_direction,
                "candidate_terms": ",".join(fitted["candidate_terms"]),
                "baseline_extra_terms": ",".join(spec.baseline_extra_terms),
                "n_rows": int(len(subset)),
                "n_items": int(subset["item_key"].nunique()),
                "n_conditions": int(
                    subset.get(
                        "analysis_condition",
                        subset.get("performance_condition", pd.Series("all", index=subset.index)),
                    ).nunique()
                ),
                "r_squared": diagnostics["r_squared"],
                "adjusted_r_squared": diagnostics["adjusted_r_squared"],
                "baseline_r_squared": fitted["baseline_r2"],
                "delta_r_squared": fitted["delta_r2"],
                "permutation_p": permutation_p,
                "rmse": diagnostics["rmse"],
                "covariance_type": diagnostics["covariance_type"],
                "n_clusters": diagnostics["n_clusters"],
                "fixed_effects": ",".join(fixed_effect_columns),
                "structural_controls": ",".join(structural_controls),
                "parallel_jobs": int(jobs),
                "permutations": int(permutations),
            })
            for index, name in enumerate(fitted["names"]):
                coefficient_rows.append({
                    "outcome": outcome,
                    "hypothesis_id": spec.hypothesis_id,
                    "hypothesis_name": spec.hypothesis_name,
                    "family": spec.family,
                    "term": name,
                    "is_candidate_term": bool(name in fitted["candidate_terms"]),
                    "coefficient": fitted["beta"][index],
                    "robust_se": fitted["se"][index],
                    "t_statistic": fitted["statistic"][index],
                    "p_value": fitted["p_value"][index],
                    "ci_95_low": fitted["ci"][index, 0],
                    "ci_95_high": fitted["ci"][index, 1],
                    "n_rows": int(len(subset)),
                    "n_items": int(subset["item_key"].nunique()),
                    "covariance_type": diagnostics["covariance_type"],
                })

        for z_name, raw_name in RAW_FEATURES.items():
            if raw_name not in subset:
                continue
            paired = subset.dropna(subset=[raw_name, outcome])
            if len(paired) < 4:
                continue
            predictor_values = pd.to_numeric(paired[raw_name], errors="coerce")
            outcome_values = pd.to_numeric(paired[outcome], errors="coerce")
            if float(predictor_values.std(ddof=0)) <= 1e-12 or float(outcome_values.std(ddof=0)) <= 1e-12:
                continue
            correlation_rows.append({
                "outcome": outcome,
                "predictor": raw_name,
                "n_rows": int(len(paired)),
                "pearson_correlation": float(
                    predictor_values.corr(outcome_values, method="pearson")
                ),
                "spearman_correlation": float(
                    predictor_values.corr(outcome_values, method="spearman")
                ),
            })

    models = pd.DataFrame(model_rows)
    if not models.empty:
        models["fdr_q"] = np.nan
        for _, indexes in models.groupby(["outcome", "family"]).groups.items():
            models.loc[indexes, "fdr_q"] = _benjamini_hochberg(
                models.loc[indexes, "permutation_p"]
            )
        models = models.sort_values(
            ["outcome", "family", "fdr_q", "permutation_p", "delta_r_squared"],
            ascending=[True, True, True, True, False],
        ).reset_index(drop=True)
    coefficients = pd.DataFrame(coefficient_rows)
    correlations = pd.DataFrame(correlation_rows)
    ranking = (
        models[models["outcome"].eq("planning_decision_accuracy")]
        .sort_values(["family", "fdr_q", "delta_r_squared"], ascending=[True, True, False])
        .reset_index(drop=True)
        if not models.empty else pd.DataFrame()
    )
    return coefficients, models, correlations, ranking


def candidate_feature_inventory(item_condition: pd.DataFrame) -> pd.DataFrame:
    """Summarise coverage and variation of candidate predictors by semantic set."""
    rows: list[dict[str, object]] = []
    raw_names = list(dict.fromkeys(RAW_FEATURES.values()))
    for semantic_set, group in item_condition.groupby("set", dropna=False):
        for feature in raw_names:
            if feature not in group:
                continue
            values = pd.to_numeric(group[feature], errors="coerce")
            valid = values.dropna()
            rows.append({
                "set": str(semantic_set),
                "feature": feature,
                "rows": int(len(group)),
                "nonmissing": int(valid.size),
                "missing_fraction": float(1.0 - valid.size / max(len(group), 1)),
                "unique_values": int(valid.nunique()),
                "mean": float(valid.mean()) if not valid.empty else np.nan,
                "std": float(valid.std(ddof=0)) if not valid.empty else np.nan,
                "minimum": float(valid.min()) if not valid.empty else np.nan,
                "maximum": float(valid.max()) if not valid.empty else np.nan,
            })
    return pd.DataFrame(rows).sort_values(["feature", "set"]).reset_index(drop=True)
