from __future__ import annotations

import itertools
import math
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import entropy, pearsonr, spearmanr, t as student_t
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize


def _normalise(embeddings: np.ndarray) -> np.ndarray:
    return normalize(np.asarray(embeddings, dtype=np.float32))


def _spread(vectors: np.ndarray) -> float:
    """Exact mean pairwise cosine distance for L2-normalised rows."""
    n = len(vectors)
    if n < 2:
        return float("nan")
    total = vectors.sum(axis=0)
    mean_similarity = (float(total @ total) - n) / (n * (n - 1))
    return 1.0 - mean_similarity


def _entropy_from_counts(counts: np.ndarray, categories: int) -> tuple[float, float]:
    probabilities = counts[counts > 0].astype(float)
    probabilities /= probabilities.sum()
    raw = float(entropy(probabilities)) if len(probabilities) else 0.0
    normalised = raw / math.log(categories) if categories > 1 else 0.0
    return normalised, math.exp(raw)


def run_ambiguity_analysis(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    n_clusters: int = 10,
    k_neighbours: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    embeddings = _normalise(embeddings)
    rounded = np.round(embeddings, 7)
    unique_count = len(np.unique(rounded, axis=0))
    effective_clusters = max(1, min(n_clusters, unique_count, len(frame)))
    if effective_clusters == 1:
        cluster_labels = np.zeros(len(frame), dtype=int)
    else:
        cluster_labels = KMeans(
            n_clusters=effective_clusters,
            random_state=seed,
            n_init=20,
        ).fit_predict(embeddings)

    keys = list(frame.groupby(["set", "item"], sort=True).groups)
    centroids: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    indices_by_key: dict[tuple[str, str], np.ndarray] = {}
    for key in keys:
        index = np.asarray(frame.index[(frame["set"] == key[0]) & (frame["item"].astype(str) == str(key[1]))])
        indices_by_key[key] = index
        vectors = embeddings[index]
        centroid = vectors.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        centroids.append(centroid)
        counts = np.bincount(cluster_labels[index], minlength=effective_clusters)
        theme_entropy, effective_themes = _entropy_from_counts(counts, effective_clusters)
        canonical_values = frame.loc[index, "canonical_item"] if "canonical_item" in frame else pd.Series(dtype=object)
        records.append({
            "set": key[0],
            "item": str(key[1]),
            "canonical_item": canonical_values.iloc[0] if len(canonical_values) else "",
            "n_contexts": len(index),
            "context_spread": _spread(vectors),
            "theme_entropy": theme_entropy,
            "effective_themes": effective_themes,
            "effective_cluster_count": effective_clusters,
        })

    centroid_matrix = np.vstack(centroids)
    similarity = centroid_matrix @ centroid_matrix.T
    np.fill_diagonal(similarity, -np.inf)
    k = max(1, min(k_neighbours, len(keys) - 1))
    hubness = np.zeros(len(keys), dtype=int)
    connectedness = np.zeros(len(keys), dtype=float)
    for row_index in range(len(keys)):
        neighbours = np.argpartition(similarity[row_index], -k)[-k:]
        hubness[neighbours] += 1
        connectedness[row_index] = float(np.mean(similarity[row_index, neighbours]))
    for index, record in enumerate(records):
        record["connectedness"] = connectedness[index]
        record["isolation"] = 1.0 - connectedness[index]
        record["hubness"] = int(hubness[index])

    item_metrics = pd.DataFrame(records)
    set_summary = (
        item_metrics.groupby("set", as_index=False)
        .agg(
            n_items=("item", "nunique"),
            total_contexts=("n_contexts", "sum"),
            context_spread=("context_spread", "mean"),
            theme_entropy=("theme_entropy", "mean"),
            effective_themes=("effective_themes", "mean"),
            connectedness=("connectedness", "mean"),
            isolation=("isolation", "mean"),
            hubness=("hubness", "mean"),
        )
        .sort_values("context_spread", ascending=False)
    )
    return item_metrics, set_summary, cluster_labels


def _classification_rows(
    y: np.ndarray,
    embeddings: np.ndarray,
    groups: np.ndarray,
    protocol: str,
    n_splits: int,
    seed: int,
) -> list[dict[str, object]]:
    unique_groups = np.unique(groups)
    n_classes = len(np.unique(y))
    chance_level = 1.0 / n_classes if n_classes else float("nan")
    splits = min(n_splits, len(unique_groups))
    if splits < 2 or n_classes < 2:
        return []
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    rows: list[dict[str, object]] = []
    try:
        iterator = splitter.split(embeddings, y, groups)
        for fold, (train, test) in enumerate(iterator, start=1):
            model = LogisticRegression(max_iter=3000, class_weight="balanced")
            model.fit(embeddings[train], y[train])
            prediction = model.predict(embeddings[test])
            rows.append({
                "protocol": protocol,
                "fold": str(fold),
                "n_classes": n_classes,
                "chance_level": chance_level,
                "n_train": len(train),
                "n_test": len(test),
                "accuracy": accuracy_score(y[test], prediction),
                "balanced_accuracy": balanced_accuracy_score(y[test], prediction),
                "macro_f1": f1_score(y[test], prediction, average="macro", zero_division=0),
            })
    except ValueError:
        return []
    if rows:
        numeric = pd.DataFrame(rows)[["n_train", "n_test", "accuracy", "balanced_accuracy", "macro_f1"]]
        for label, values in (("mean", numeric.mean()), ("std", numeric.std(ddof=0))):
            rows.append({
                "protocol": protocol,
                "fold": label,
                "n_classes": n_classes,
                "chance_level": chance_level,
                **values.to_dict(),
            })
    return rows


def evaluate_set_classification(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    embeddings = _normalise(embeddings)
    y = frame["set"].astype(str).to_numpy()
    rows: list[dict[str, object]] = []
    unseen_items = (frame["set"].astype(str) + "::" + frame["item"].astype(str)).to_numpy()
    rows.extend(_classification_rows(y, embeddings, unseen_items, "unseen_items", n_splits, seed))
    if "canonical_item" in frame and frame["canonical_item"].nunique(dropna=True) > 1:
        canonical_groups = frame["canonical_item"].fillna("").astype(str).to_numpy()
        rows.extend(
            _classification_rows(
                y, embeddings, canonical_groups, "unseen_canonical_items", n_splits, seed
            )
        )
    if "context_id" in frame and frame["context_id"].fillna("").astype(str).str.len().gt(0).sum() > 0:
        context_groups = frame["context_id"].fillna("").astype(str).to_numpy()
        rows.extend(
            _classification_rows(
                y, embeddings, context_groups, "unseen_base_contexts", n_splits, seed
            )
        )
    if "trial_id" in frame and frame["trial_id"].astype(str).str.len().gt(0).sum() > 0:
        trial_groups = frame["trial_id"].fillna("").astype(str).to_numpy()
        rows.extend(_classification_rows(y, embeddings, trial_groups, "unseen_trials", n_splits, seed))
    return pd.DataFrame(rows)


def leakage_diagnostics(classification: pd.DataFrame) -> pd.DataFrame:
    if classification.empty:
        return pd.DataFrame()
    means = classification[classification["fold"] == "mean"].copy()
    records: list[dict[str, object]] = []
    for protocol, group in means.groupby("protocol"):
        values = {row["representation"]: float(row["balanced_accuracy"]) for _, row in group.iterrows()}
        if not values:
            continue
        chance_values = group.get("chance_level", pd.Series(dtype=float)).dropna()
        chance = float(chance_values.iloc[0]) if len(chance_values) else 1.0 / max(len(values), 1)
        records.append({
            "protocol": protocol,
            "chance_level": chance,
            "unmasked_accuracy": values.get("sentence", float("nan")),
            "target_masked_accuracy": values.get("masked_target", float("nan")),
            "all_labels_masked_accuracy": values.get("masked_all", float("nan")),
            "target_token_contribution": values.get("sentence", float("nan")) - values.get("masked_target", float("nan")),
            "other_label_contribution": values.get("masked_target", float("nan")) - values.get("masked_all", float("nan")),
            "residual_above_chance": values.get("masked_all", float("nan")) - chance,
        })
    return pd.DataFrame(records)


def matched_relabelling_analysis(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "match_id" not in frame or frame["match_id"].astype(str).str.len().eq(0).all():
        return pd.DataFrame(), pd.DataFrame()
    embeddings = _normalise(embeddings)
    records: list[dict[str, object]] = []
    all_sets = sorted(frame["set"].astype(str).unique())
    pair_names = list(itertools.combinations(all_sets, 2))
    for match_id, indices in frame.groupby("match_id").groups.items():
        by_set = {str(frame.loc[index, "set"]): index for index in indices}
        for left, right in pair_names:
            if left not in by_set or right not in by_set:
                continue
            cosine = float(embeddings[by_set[left]] @ embeddings[by_set[right]])
            records.append({
                "match_id": match_id,
                "left_set": left,
                "right_set": right,
                "cosine_similarity": cosine,
                "cosine_distance": 1.0 - cosine,
            })
    detail = pd.DataFrame(records)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = (
        detail.groupby(["left_set", "right_set"], as_index=False)
        .agg(
            n_pairs=("cosine_distance", "size"),
            mean_cosine_distance=("cosine_distance", "mean"),
            median_cosine_distance=("cosine_distance", "median"),
            p90_cosine_distance=("cosine_distance", lambda values: values.quantile(0.9)),
        )
    )
    return detail, summary


def pairwise_set_tests(
    item_metrics: pd.DataFrame,
    metrics: Sequence[str] = ("context_spread", "theme_entropy", "connectedness"),
    permutations: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    if "canonical_item" not in item_metrics:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    sets = sorted(item_metrics["set"].unique())
    records: list[dict[str, object]] = []
    for left, right in itertools.combinations(sets, 2):
        left_frame = item_metrics[item_metrics["set"] == left].set_index("canonical_item")
        right_frame = item_metrics[item_metrics["set"] == right].set_index("canonical_item")
        common = left_frame.index.intersection(right_frame.index)
        for metric in metrics:
            differences = (
                left_frame.loc[common, metric].astype(float).to_numpy()
                - right_frame.loc[common, metric].astype(float).to_numpy()
            )
            differences = differences[np.isfinite(differences)]
            if len(differences) < 2:
                continue
            observed = float(np.mean(differences))
            boot = np.asarray([
                np.mean(rng.choice(differences, size=len(differences), replace=True))
                for _ in range(max(200, min(permutations, 5000)))
            ])
            signs = rng.choice((-1.0, 1.0), size=(permutations, len(differences)))
            permuted = np.mean(signs * differences, axis=1)
            p_value = (1.0 + np.sum(np.abs(permuted) >= abs(observed))) / (permutations + 1.0)
            records.append({
                "metric": metric,
                "left_set": left,
                "right_set": right,
                "n_matched_items": len(differences),
                "mean_difference_left_minus_right": observed,
                "ci_2.5": float(np.quantile(boot, 0.025)),
                "ci_97.5": float(np.quantile(boot, 0.975)),
                "paired_sign_permutation_p": p_value,
            })
    return pd.DataFrame(records)


def representative_contexts(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    item_metrics: pd.DataFrame,
    items_per_set: int = 5,
) -> pd.DataFrame:
    embeddings = _normalise(embeddings)
    selected = (
        item_metrics.sort_values("context_spread", ascending=False)
        .groupby("set", group_keys=False)
        .head(items_per_set)
    )
    records: list[dict[str, object]] = []
    for _, item_row in selected.iterrows():
        mask = (frame["set"] == item_row["set"]) & (frame["item"].astype(str) == str(item_row["item"]))
        indices = np.flatnonzero(mask.to_numpy())
        if len(indices) == 0:
            continue
        vectors = embeddings[indices]
        centroid = vectors.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        similarities = vectors @ centroid
        central = int(np.argmax(similarities))
        peripheral = int(np.argmin(similarities))
        pairwise = vectors @ vectors.T
        np.fill_diagonal(pairwise, np.inf)
        dissimilar = np.unravel_index(np.argmin(pairwise), pairwise.shape)
        choices = [
            ("central", central, similarities[central]),
            ("peripheral", peripheral, similarities[peripheral]),
            ("dissimilar_a", int(dissimilar[0]), pairwise[dissimilar]),
            ("dissimilar_b", int(dissimilar[1]), pairwise[dissimilar]),
        ]
        for kind, local_index, score in choices:
            source_row = frame.iloc[indices[local_index]]
            records.append({
                "set": item_row["set"],
                "item": item_row["item"],
                "kind": kind,
                "sentence": source_row["sentence"],
                "source": source_row.get("source", ""),
                "domain": source_row.get("domain", ""),
                "trial_id": source_row.get("trial_id", ""),
                "context_id": source_row.get("context_id", ""),
                "base_set": source_row.get("base_set", ""),
                "counterfactual_mode": source_row.get("counterfactual_mode", ""),
                "score": float(score),
            })
    return pd.DataFrame(records)


def factor_variance(frame: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """Descriptive variance decomposition robust to mixed-source missing metadata.

    pandas may fail when grouping nullable categorical/boolean columns with dropna=False.
    Normalising all levels to strings with an explicit missing sentinel also makes the
    reported level count reproducible across pandas versions.
    """
    embeddings = _normalise(embeddings)
    grand = embeddings.mean(axis=0)
    total_ss = float(np.sum((embeddings - grand) ** 2))
    records: list[dict[str, object]] = []
    for factor in (
        "set", "domain", "role", "trial_id", "source", "base_set",
        "counterfactual_mode", "observed_surface", "reasoning_style",
    ):
        if factor not in frame:
            continue
        levels = (
            frame[factor]
            .astype("object")
            .where(frame[factor].notna(), "__MISSING__")
            .astype(str)
        )
        unique_levels = levels.unique()
        if len(unique_levels) < 2:
            continue
        between = 0.0
        level_values = levels.to_numpy()
        for level in unique_levels:
            positions = np.flatnonzero(level_values == level)
            if len(positions) == 0:
                continue
            group = embeddings[positions]
            centroid = group.mean(axis=0)
            between += len(group) * float(np.sum((centroid - grand) ** 2))
        records.append({
            "factor": factor,
            "levels": int(len(unique_levels)),
            "between_ss": between,
            "total_ss": total_ss,
            "eta_squared_descriptive": between / total_ss if total_ss else float("nan"),
        })
    if not records:
        return pd.DataFrame(
            columns=["factor", "levels", "between_ss", "total_ss", "eta_squared_descriptive"]
        )
    return pd.DataFrame(records).sort_values("eta_squared_descriptive", ascending=False)


def _energy_distance_cosine(x: np.ndarray, y: np.ndarray) -> float:
    xy = 1.0 - x @ y.T
    xx = 1.0 - x @ x.T
    yy = 1.0 - y @ y.T
    return float(2 * xy.mean() - xx.mean() - yy.mean())


def domain_contrast(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    experiment_domain: str = "experiment",
    generic_domain: str = "generic",
    k_neighbours: int = 10,
    permutations: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "domain" not in frame or not {experiment_domain, generic_domain}.issubset(set(frame["domain"])):
        return pd.DataFrame(), pd.DataFrame()
    embeddings = _normalise(embeddings)
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for (set_name, item), indices in frame.groupby(["set", "item"]).groups.items():
        indices = np.asarray(indices)
        domains = frame.loc[indices, "domain"].astype(str).to_numpy()
        exp_local = np.flatnonzero(domains == experiment_domain)
        gen_local = np.flatnonzero(domains == generic_domain)
        if len(exp_local) < 2 or len(gen_local) < 2:
            continue
        vectors = embeddings[indices]
        x, y = vectors[exp_local], vectors[gen_local]
        cx, cy = x.mean(axis=0), y.mean(axis=0)
        cx /= max(np.linalg.norm(cx), 1e-12)
        cy /= max(np.linalg.norm(cy), 1e-12)
        shift = 1.0 - float(cx @ cy)

        similarity = vectors @ vectors.T
        np.fill_diagonal(similarity, -np.inf)
        k = min(k_neighbours, len(vectors) - 1)
        mixing = []
        for row_index in range(len(vectors)):
            neighbours = np.argpartition(similarity[row_index], -k)[-k:]
            mixing.append(float(np.mean(domains[neighbours] != domains[row_index])))

        combined = np.vstack([x, y])
        n_x = len(x)
        permuted_shifts = []
        for _ in range(permutations):
            order = rng.permutation(len(combined))
            px, py = combined[order[:n_x]], combined[order[n_x:]]
            pcx, pcy = px.mean(axis=0), py.mean(axis=0)
            pcx /= max(np.linalg.norm(pcx), 1e-12)
            pcy /= max(np.linalg.norm(pcy), 1e-12)
            permuted_shifts.append(1.0 - float(pcx @ pcy))
        p_value = (1 + np.sum(np.asarray(permuted_shifts) >= shift)) / (permutations + 1)
        records.append({
            "set": set_name,
            "item": str(item),
            "n_experiment": len(x),
            "n_generic": len(y),
            "experiment_spread": _spread(x),
            "generic_spread": _spread(y),
            "centroid_shift_cosine_distance": shift,
            "cosine_energy_distance": _energy_distance_cosine(x, y),
            "cross_domain_knn_mixing": float(np.mean(mixing)),
            "centroid_shift_permutation_p": p_value,
        })
    detail = pd.DataFrame(records)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = (
        detail.groupby("set", as_index=False)
        .agg(
            n_items=("item", "nunique"),
            experiment_spread=("experiment_spread", "mean"),
            generic_spread=("generic_spread", "mean"),
            centroid_shift=("centroid_shift_cosine_distance", "mean"),
            energy_distance=("cosine_energy_distance", "mean"),
            cross_domain_knn_mixing=("cross_domain_knn_mixing", "mean"),
            significant_shift_fraction=("centroid_shift_permutation_p", lambda values: float(np.mean(values < 0.05))),
        )
    )
    return detail, summary


def evaluate_domain_classification(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    if "domain" not in frame or frame["domain"].nunique() < 2:
        return pd.DataFrame()
    y = frame["domain"].astype(str).to_numpy()
    groups = (frame["set"].astype(str) + "::" + frame["item"].astype(str)).to_numpy()
    return pd.DataFrame(_classification_rows(y, _normalise(embeddings), groups, "unseen_items", n_splits, seed))


def _transfer_evaluation_rows(
    y_true: np.ndarray,
    prediction: np.ndarray,
    labels: list[str],
    direction: str,
    protocol: str,
    fold: str,
    n_train: int,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    """Create overall, per-set, and confusion rows for one transfer evaluation."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        prediction,
        labels=labels,
        zero_division=0,
    )
    present = support > 0
    balanced = float(np.mean(recall[present])) if np.any(present) else float("nan")
    macro = float(np.mean(f1[present])) if np.any(present) else float("nan")
    overall = {
        "direction": direction,
        "protocol": protocol,
        "fold": str(fold),
        "n_classes": len(labels),
        "chance_level": 1.0 / len(labels) if labels else float("nan"),
        "n_train": int(n_train),
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": balanced,
        "macro_f1": macro,
    }
    per_set = []
    for index, label in enumerate(labels):
        per_set.append({
            "direction": direction,
            "protocol": protocol,
            "fold": str(fold),
            "set": label,
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        })
    matrix = confusion_matrix(y_true, prediction, labels=labels)
    confusion = []
    for actual_index, actual in enumerate(labels):
        for predicted_index, predicted in enumerate(labels):
            confusion.append({
                "direction": direction,
                "protocol": protocol,
                "fold": str(fold),
                "actual_set": actual,
                "predicted_set": predicted,
                "count": int(matrix[actual_index, predicted_index]),
            })
    return overall, per_set, confusion


def _append_mean_std(
    frame: pd.DataFrame,
    grouping: list[str],
    numeric_columns: list[str],
) -> pd.DataFrame:
    """Append mean/std rows while preserving ordinary fold rows."""
    if frame.empty:
        return frame
    summaries: list[dict[str, object]] = []
    for keys, group in frame[~frame["fold"].isin(["mean", "std"])].groupby(grouping, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(grouping, keys))
        for label, values in (("mean", group[numeric_columns].mean()), ("std", group[numeric_columns].std(ddof=0))):
            summaries.append({**base, "fold": label, **values.to_dict()})
    if not summaries:
        return frame
    return pd.concat([frame, pd.DataFrame(summaries)], ignore_index=True, sort=False)


def evaluate_cross_domain_set_transfer(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    experiment_domain: str = "experiment",
    generic_domain: str = "generic",
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Directly test semantic-set transfer between generic and task contexts.

    Two protocols are reported in each direction:

    * ``same_items`` trains in one domain and tests the same item pool in the other.
      This measures domain transfer when the surface labels have been observed.
    * ``unseen_items`` holds out complete set/item pairs, trains only on source-domain
      contexts for the remaining labels, and tests target-domain contexts for unseen labels.
      This measures transfer of the broader semantic category rather than item memorisation.
    """
    if "domain" not in frame:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    domains = set(frame["domain"].astype(str))
    if not {experiment_domain, generic_domain}.issubset(domains):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    embeddings = _normalise(embeddings)
    labels = sorted(frame["set"].astype(str).unique().tolist())
    item_key = frame["set"].astype(str) + "::" + frame["item"].astype(str)
    overall_rows: list[dict[str, object]] = []
    per_set_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []

    directions = [
        (generic_domain, experiment_domain, "generic_to_experiment"),
        (experiment_domain, generic_domain, "experiment_to_generic"),
    ]
    for source_domain, target_domain, direction in directions:
        source_positions = np.flatnonzero(frame["domain"].astype(str).to_numpy() == source_domain)
        target_positions = np.flatnonzero(frame["domain"].astype(str).to_numpy() == target_domain)
        if len(source_positions) == 0 or len(target_positions) == 0:
            continue
        y_source = frame.iloc[source_positions]["set"].astype(str).to_numpy()
        y_target = frame.iloc[target_positions]["set"].astype(str).to_numpy()
        if len(np.unique(y_source)) < 2 or set(labels) - set(np.unique(y_source)):
            continue

        model = LogisticRegression(max_iter=3000, class_weight="balanced")
        model.fit(embeddings[source_positions], y_source)
        prediction = model.predict(embeddings[target_positions])
        overall, per_set, confusion = _transfer_evaluation_rows(
            y_target,
            prediction,
            labels,
            direction,
            "same_items",
            "all",
            len(source_positions),
        )
        overall_rows.append(overall)
        per_set_rows.extend(per_set)
        confusion_rows.extend(confusion)

        item_table = (
            frame.loc[frame["domain"].astype(str).isin([source_domain, target_domain]), ["set", "item"]]
            .astype(str)
            .drop_duplicates()
            .assign(item_key=lambda value: value["set"] + "::" + value["item"])
            .reset_index(drop=True)
        )
        class_counts = item_table["set"].value_counts()
        splits = min(n_splits, int(class_counts.min())) if not class_counts.empty else 0
        if splits < 2:
            continue
        splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
        # One row per item means the row index itself is a valid unique grouping variable.
        dummy = np.zeros((len(item_table), 1), dtype=float)
        for fold, (train_items, test_items) in enumerate(
            splitter.split(dummy, item_table["set"].to_numpy(), item_table.index.to_numpy()),
            start=1,
        ):
            train_keys = set(item_table.iloc[train_items]["item_key"])
            test_keys = set(item_table.iloc[test_items]["item_key"])
            source_mask = (
                (frame["domain"].astype(str) == source_domain)
                & item_key.isin(train_keys)
            ).to_numpy()
            target_mask = (
                (frame["domain"].astype(str) == target_domain)
                & item_key.isin(test_keys)
            ).to_numpy()
            train_positions = np.flatnonzero(source_mask)
            test_positions = np.flatnonzero(target_mask)
            if len(train_positions) == 0 or len(test_positions) == 0:
                continue
            y_train = frame.iloc[train_positions]["set"].astype(str).to_numpy()
            y_test = frame.iloc[test_positions]["set"].astype(str).to_numpy()
            if set(labels) - set(np.unique(y_train)):
                continue
            model = LogisticRegression(max_iter=3000, class_weight="balanced")
            model.fit(embeddings[train_positions], y_train)
            prediction = model.predict(embeddings[test_positions])
            overall, per_set, confusion = _transfer_evaluation_rows(
                y_test,
                prediction,
                labels,
                direction,
                "unseen_items",
                str(fold),
                len(train_positions),
            )
            overall_rows.append(overall)
            per_set_rows.extend(per_set)
            confusion_rows.extend(confusion)

    overall_frame = pd.DataFrame(overall_rows)
    per_set_frame = pd.DataFrame(per_set_rows)
    confusion_frame = pd.DataFrame(confusion_rows)
    if not overall_frame.empty:
        fold_rows = overall_frame[overall_frame["fold"].astype(str).str.fullmatch(r"\d+")].copy()
        if not fold_rows.empty:
            fold_rows = _append_mean_std(
                fold_rows,
                ["direction", "protocol", "n_classes", "chance_level"],
                ["n_train", "n_test", "accuracy", "balanced_accuracy", "macro_f1"],
            )
            overall_frame = pd.concat(
                [overall_frame[~overall_frame["fold"].astype(str).str.fullmatch(r"\d+")], fold_rows],
                ignore_index=True,
                sort=False,
            )
    if not per_set_frame.empty:
        fold_rows = per_set_frame[per_set_frame["fold"].astype(str).str.fullmatch(r"\d+")].copy()
        if not fold_rows.empty:
            fold_rows = _append_mean_std(
                fold_rows,
                ["direction", "protocol", "set"],
                ["support", "precision", "recall", "f1"],
            )
            per_set_frame = pd.concat(
                [per_set_frame[~per_set_frame["fold"].astype(str).str.fullmatch(r"\d+")], fold_rows],
                ignore_index=True,
                sort=False,
            )
    return overall_frame, per_set_frame, confusion_frame



def _item_key(frame: pd.DataFrame) -> pd.Series:
    return frame["set"].astype(str) + "::" + frame["item"].astype(str)


def evaluate_item_level_transfer(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    contrast_detail: pd.DataFrame | None = None,
    experiment_domain: str = "experiment",
    generic_domain: str = "generic",
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Return held-out generic→task performance for every semantic item.

    Each set/item pair is assigned to exactly one test fold. The classifier is
    trained only on generic contexts belonging to the remaining items and is
    evaluated on task contexts for the held-out items. The returned item-level
    recall is therefore the fraction of task contexts for that item whose
    semantic set was predicted correctly.
    """
    if "domain" not in frame:
        return pd.DataFrame()
    domains = set(frame["domain"].astype(str))
    if not {experiment_domain, generic_domain}.issubset(domains):
        return pd.DataFrame()

    vectors = _normalise(embeddings)
    labels = sorted(frame["set"].astype(str).unique().tolist())
    item_key = _item_key(frame)
    domain_mask = frame["domain"].astype(str).isin([generic_domain, experiment_domain])
    item_table = (
        frame.loc[domain_mask, ["set", "item"]]
        .astype(str)
        .drop_duplicates()
        .assign(item_key=lambda value: value["set"] + "::" + value["item"])
        .reset_index(drop=True)
    )
    # Only evaluate items represented in both domains.
    domain_counts = (
        frame.loc[domain_mask]
        .assign(item_key=item_key[domain_mask].to_numpy())
        .groupby("item_key")["domain"]
        .nunique()
    )
    common_keys = set(domain_counts[domain_counts >= 2].index.astype(str))
    item_table = item_table[item_table["item_key"].isin(common_keys)].reset_index(drop=True)
    class_counts = item_table["set"].value_counts()
    splits = min(n_splits, int(class_counts.min())) if not class_counts.empty else 0
    if splits < 2:
        return pd.DataFrame()

    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    dummy = np.zeros((len(item_table), 1), dtype=float)
    records: list[dict[str, object]] = []
    for fold, (train_items, test_items) in enumerate(
        splitter.split(dummy, item_table["set"].to_numpy(), item_table.index.to_numpy()),
        start=1,
    ):
        train_keys = set(item_table.iloc[train_items]["item_key"])
        test_keys = set(item_table.iloc[test_items]["item_key"])
        train_mask = (
            frame["domain"].astype(str).eq(generic_domain)
            & item_key.isin(train_keys)
        ).to_numpy()
        test_mask = (
            frame["domain"].astype(str).eq(experiment_domain)
            & item_key.isin(test_keys)
        ).to_numpy()
        train_positions = np.flatnonzero(train_mask)
        test_positions = np.flatnonzero(test_mask)
        if len(train_positions) == 0 or len(test_positions) == 0:
            continue
        y_train = frame.iloc[train_positions]["set"].astype(str).to_numpy()
        if set(labels) - set(np.unique(y_train)):
            continue
        model = LogisticRegression(max_iter=3000, class_weight="balanced")
        model.fit(vectors[train_positions], y_train)
        prediction = model.predict(vectors[test_positions])
        probabilities = model.predict_proba(vectors[test_positions])
        class_to_column = {label: index for index, label in enumerate(model.classes_)}
        tested = frame.iloc[test_positions].copy()
        tested["_prediction"] = prediction
        tested["_position"] = test_positions
        tested["_local_position"] = np.arange(len(test_positions))
        tested["_item_key"] = _item_key(tested).to_numpy()

        for key, group in tested.groupby("_item_key", sort=True):
            semantic_set = str(group["set"].iloc[0])
            true_column = class_to_column.get(semantic_set)
            if true_column is None:
                continue
            local = group["_local_position"].to_numpy(dtype=int)
            item_probabilities = probabilities[local]
            true_probability = item_probabilities[:, true_column]
            if item_probabilities.shape[1] > 1:
                other_probability = np.max(
                    np.delete(item_probabilities, true_column, axis=1), axis=1
                )
            else:
                other_probability = np.zeros(len(item_probabilities), dtype=float)
            item_prediction = prediction[local]
            correct = item_prediction == semantic_set
            probability_entropy = -np.sum(
                item_probabilities * np.log(np.clip(item_probabilities, 1e-12, 1.0)),
                axis=1,
            )
            if item_probabilities.shape[1] > 1:
                probability_entropy /= math.log(item_probabilities.shape[1])
            predicted_values, predicted_counts = np.unique(item_prediction, return_counts=True)
            mode_prediction = str(predicted_values[int(np.argmax(predicted_counts))])
            item_name = str(group["item"].iloc[0])
            generic_count = int(
                np.sum(
                    frame["domain"].astype(str).eq(generic_domain)
                    & frame["set"].astype(str).eq(semantic_set)
                    & frame["item"].astype(str).eq(item_name)
                )
            )
            records.append({
                "set": semantic_set,
                "item": item_name,
                "item_key": str(key),
                "fold": int(fold),
                "n_generic_contexts": generic_count,
                "n_task_contexts": int(len(group)),
                "correct_contexts": int(np.sum(correct)),
                "item_recall": float(np.mean(correct)),
                "mean_true_class_probability": float(np.mean(true_probability)),
                "mean_log_loss": float(-np.mean(np.log(np.clip(true_probability, 1e-12, 1.0)))),
                "mean_margin": float(np.mean(true_probability - other_probability)),
                "mean_prediction_entropy": float(np.mean(probability_entropy)),
                "modal_predicted_set": mode_prediction,
                "modal_prediction_fraction": float(np.max(predicted_counts) / len(item_prediction)),
            })

    detail = pd.DataFrame(records)
    if detail.empty:
        return detail
    if contrast_detail is not None and not contrast_detail.empty:
        geometry = contrast_detail.copy()
        geometry["set"] = geometry["set"].astype(str)
        geometry["item"] = geometry["item"].astype(str)
        detail = detail.merge(geometry, on=["set", "item"], how="left", validate="one_to_one")
    if {"centroid_shift_cosine_distance", "generic_spread"}.issubset(detail.columns):
        detail["relative_shift"] = (
            detail["centroid_shift_cosine_distance"]
            / detail["generic_spread"].replace(0, np.nan)
        )
        detail["generic_spread_minus_shift"] = (
            detail["generic_spread"] - detail["centroid_shift_cosine_distance"]
        )
    if {"generic_spread", "experiment_spread"}.issubset(detail.columns):
        detail["generic_minus_task_spread"] = detail["generic_spread"] - detail["experiment_spread"]
        detail["generic_to_task_spread_ratio"] = (
            detail["generic_spread"] / detail["experiment_spread"].replace(0, np.nan)
        )
    return detail.sort_values(["set", "item"]).reset_index(drop=True)


def _safe_zscore(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    scale = float(numeric.std(ddof=0))
    if not np.isfinite(scale) or scale <= 1e-12:
        return pd.Series(np.zeros(len(numeric), dtype=float), index=numeric.index)
    return (numeric - float(numeric.mean())) / scale


def _design_matrix(
    frame: pd.DataFrame,
    terms: Sequence[str],
    fixed_effect_columns: Sequence[str] = (),
) -> tuple[np.ndarray, list[str]]:
    columns: list[np.ndarray] = [np.ones(len(frame), dtype=float)]
    names = ["intercept"]
    for term in terms:
        values = pd.to_numeric(frame[term], errors="coerce").to_numpy(dtype=float)
        if np.nanstd(values) <= 1e-12:
            continue
        columns.append(values)
        names.append(term)
    for fixed_effect in fixed_effect_columns:
        if fixed_effect not in frame or frame[fixed_effect].astype(str).nunique() < 2:
            continue
        dummies = pd.get_dummies(
            frame[fixed_effect].astype(str),
            prefix=fixed_effect,
            drop_first=True,
            dtype=float,
        )
        for name in dummies.columns:
            columns.append(dummies[name].to_numpy(dtype=float))
            names.append(str(name))
    return np.column_stack(columns), names


def _ols_robust(
    y: np.ndarray,
    x: np.ndarray,
    cluster: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """OLS with HC3 or item-cluster robust covariance, using only NumPy/SciPy."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    xtx_inverse = np.linalg.pinv(x.T @ x)
    beta = xtx_inverse @ x.T @ y
    fitted = x @ beta
    residual = y - fitted
    n = len(y)
    rank = int(np.linalg.matrix_rank(x))
    if cluster is None:
        leverage = np.sum((x @ xtx_inverse) * x, axis=1)
        adjusted = residual / np.clip(1.0 - leverage, 1e-8, None)
        meat = x.T @ ((adjusted ** 2)[:, None] * x)
        covariance = xtx_inverse @ meat @ xtx_inverse
        inference_df = max(1, n - rank)
        covariance_type = "HC3"
        n_clusters = float("nan")
    else:
        cluster = np.asarray(cluster).astype(str)
        unique_clusters = np.unique(cluster)
        meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
        for value in unique_clusters:
            positions = np.flatnonzero(cluster == value)
            score = x[positions].T @ residual[positions]
            meat += np.outer(score, score)
        groups = len(unique_clusters)
        correction = 1.0
        if groups > 1 and n > rank:
            correction = (groups / (groups - 1)) * ((n - 1) / (n - rank))
        covariance = correction * (xtx_inverse @ meat @ xtx_inverse)
        inference_df = max(1, groups - 1)
        covariance_type = "cluster_item"
        n_clusters = float(groups)
    standard_error = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    statistic = np.divide(
        beta,
        standard_error,
        out=np.full_like(beta, np.nan),
        where=standard_error > 1e-12,
    )
    p_value = 2.0 * student_t.sf(np.abs(statistic), df=inference_df)
    critical = float(student_t.ppf(0.975, df=inference_df))
    ci_low = beta - critical * standard_error
    ci_high = beta + critical * standard_error
    total_ss = float(np.sum((y - y.mean()) ** 2))
    residual_ss = float(np.sum(residual ** 2))
    r_squared = 1.0 - residual_ss / total_ss if total_ss > 0 else float("nan")
    residual_df = max(1, n - rank)
    adjusted_r_squared = (
        1.0 - (1.0 - r_squared) * (n - 1) / residual_df
        if np.isfinite(r_squared) and n > 1
        else float("nan")
    )
    diagnostics = {
        "n_items": float(n),
        "rank": float(rank),
        "residual_df": float(residual_df),
        "r_squared": r_squared,
        "adjusted_r_squared": adjusted_r_squared,
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "covariance_type": covariance_type,
        "n_clusters": n_clusters,
    }
    return beta, standard_error, statistic, p_value, np.column_stack([ci_low, ci_high]), diagnostics


def _r_squared(y: np.ndarray, x: np.ndarray) -> float:
    beta = np.linalg.pinv(x) @ y
    residual = y - x @ beta
    total = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - float(np.sum(residual ** 2)) / total if total > 0 else float("nan")


def _permuted_outcome(
    frame: pd.DataFrame,
    outcome: str,
    rng: np.random.Generator,
    within_set: bool,
    cluster_column: str | None = None,
    order_column: str | None = None,
) -> np.ndarray:
    """Shuffle outcomes while preserving semantic-set and repeated-item structure."""
    result = frame[outcome].to_numpy(dtype=float).copy()
    strata = frame["set"].astype(str) if within_set and "set" in frame else pd.Series("all", index=frame.index)
    for _, stratum_index in strata.groupby(strata).groups.items():
        positions = np.asarray(list(stratum_index), dtype=int)
        if cluster_column is None or cluster_column not in frame:
            result[positions] = result[rng.permutation(positions)]
            continue
        local = frame.iloc[positions]
        blocks: dict[int, list[np.ndarray]] = {}
        for _, group in local.groupby(cluster_column, sort=False):
            if order_column is not None and order_column in group:
                group = group.sort_values(order_column)
            block = group.index.to_numpy(dtype=int)
            blocks.setdefault(len(block), []).append(block)
        for equal_length_blocks in blocks.values():
            order = rng.permutation(len(equal_length_blocks))
            original = result.copy()
            for destination_index, source_index in enumerate(order):
                destination = equal_length_blocks[destination_index]
                source = equal_length_blocks[source_index]
                result[destination] = original[source]
    return result


def _fixed_effect_residuals(
    frame: pd.DataFrame,
    column: str,
    fixed_effect_columns: Sequence[str],
) -> np.ndarray:
    x, _ = _design_matrix(frame, [], fixed_effect_columns)
    y = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return y - x @ (np.linalg.pinv(x) @ y)


def analyse_shift_spread_performance(
    item_frame: pd.DataFrame,
    fixed_effect_columns: Sequence[str] = ("set",),
    cluster_column: str | None = None,
    permutations: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Test whether domain shift and generic spread predict held-out transfer.

    The primary outcome is the mean probability assigned to the true semantic
    set. Item recall and classification margin are reported as complementary
    outcomes. Continuous predictors are z-scored, so their coefficients are
    directly comparable. Set fixed effects make the key coefficients primarily
    within-set relationships rather than five-point class-average comparisons.
    """
    required = {
        "set", "item", "item_recall", "mean_true_class_probability",
        "mean_margin", "centroid_shift_cosine_distance", "generic_spread",
        "experiment_spread",
    }
    if item_frame.empty or not required.issubset(item_frame.columns):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    data = item_frame.copy().reset_index(drop=True)
    if "item_key" not in data:
        data["item_key"] = data["set"].astype(str) + "::" + data["item"].astype(str)
    if "relative_shift" not in data:
        data["relative_shift"] = (
            data["centroid_shift_cosine_distance"]
            / data["generic_spread"].replace(0, np.nan)
        )
    complete_columns = list(required) + [column for column in fixed_effect_columns if column in data]
    if cluster_column is not None and cluster_column in data:
        complete_columns.append(cluster_column)
    data = data.dropna(subset=complete_columns).reset_index(drop=True)
    if len(data) < 10:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    data["z_shift"] = _safe_zscore(data["centroid_shift_cosine_distance"])
    data["z_generic_spread"] = _safe_zscore(data["generic_spread"])
    data["z_relative_shift"] = _safe_zscore(data["relative_shift"])
    data["z_shift_x_spread"] = data["z_shift"] * data["z_generic_spread"]

    models = [
        ("shift_only_pooled", ["z_shift"], ()),
        ("shift_spread_pooled", ["z_shift", "z_generic_spread"], ()),
        (
            "shift_spread_interaction_pooled",
            ["z_shift", "z_generic_spread", "z_shift_x_spread"],
            (),
        ),
        (
            "shift_spread_set_fixed_effects",
            ["z_shift", "z_generic_spread"],
            tuple(fixed_effect_columns),
        ),
        (
            "shift_spread_interaction_set_fixed_effects",
            ["z_shift", "z_generic_spread", "z_shift_x_spread"],
            tuple(fixed_effect_columns),
        ),
        (
            "relative_shift_set_fixed_effects",
            ["z_relative_shift"],
            tuple(fixed_effect_columns),
        ),
    ]
    outcomes = ["mean_true_class_probability", "item_recall", "mean_margin"]
    coefficient_rows: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    cluster = (
        data[cluster_column].astype(str).to_numpy()
        if cluster_column is not None and cluster_column in data
        else None
    )

    for outcome in outcomes:
        y = data[outcome].to_numpy(dtype=float)
        for model_name, terms, fixed_effects in models:
            x, names = _design_matrix(data, terms, fixed_effects)
            beta, se, statistic, p_value, intervals, diagnostics = _ols_robust(y, x, cluster=cluster)
            baseline_x, _ = _design_matrix(data, [], fixed_effects)
            baseline_r2 = _r_squared(y, baseline_x)
            delta_r2 = diagnostics["r_squared"] - baseline_r2
            permutation_p = float("nan")
            if permutations > 0 and np.isfinite(delta_r2):
                exceed = 0
                within_set = bool(fixed_effects)
                for _ in range(permutations):
                    permuted_y = _permuted_outcome(
                        data,
                        outcome,
                        rng,
                        within_set=within_set,
                        cluster_column=cluster_column,
                        order_column="run_id" if "run_id" in data else None,
                    )
                    permuted_delta = _r_squared(permuted_y, x) - _r_squared(permuted_y, baseline_x)
                    exceed += int(permuted_delta >= delta_r2 - 1e-15)
                permutation_p = (exceed + 1) / (permutations + 1)
            model_rows.append({
                "outcome": outcome,
                "model": model_name,
                "predictors": "+".join(terms),
                "fixed_effects": "+".join(fixed_effects) if fixed_effects else "none",
                "n_items": int(diagnostics["n_items"]),
                "n_sets": int(data["set"].nunique()),
                "rank": int(diagnostics["rank"]),
                "residual_df": int(diagnostics["residual_df"]),
                "covariance_type": diagnostics["covariance_type"],
                "n_clusters": diagnostics["n_clusters"],
                "r_squared": diagnostics["r_squared"],
                "adjusted_r_squared": diagnostics["adjusted_r_squared"],
                "rmse": diagnostics["rmse"],
                "baseline_r_squared": baseline_r2,
                "delta_r_squared": delta_r2,
                "geometry_permutation_p": permutation_p,
                "permutation_scheme": (
                    "item_blocks_within_set" if cluster_column is not None and fixed_effects
                    else "within_set" if fixed_effects
                    else "item_blocks_global" if cluster_column is not None
                    else "global"
                ),
                "permutations": int(permutations),
            })
            for index, term in enumerate(names):
                coefficient_rows.append({
                    "outcome": outcome,
                    "model": model_name,
                    "term": term,
                    "coefficient": float(beta[index]),
                    "robust_se": float(se[index]),
                    "t_statistic": float(statistic[index]),
                    "p_value": float(p_value[index]),
                    "ci_95_low": float(intervals[index, 0]),
                    "ci_95_high": float(intervals[index, 1]),
                })

    correlation_rows: list[dict[str, object]] = []
    predictors = [
        "centroid_shift_cosine_distance", "generic_spread", "relative_shift",
        "cosine_energy_distance", "cross_domain_knn_mixing",
    ]
    for outcome in outcomes:
        for predictor in predictors:
            if predictor not in data:
                continue
            subset = data[[outcome, predictor] + [c for c in fixed_effect_columns if c in data]].dropna()
            if len(subset) < 4 or subset[predictor].nunique() < 2 or subset[outcome].nunique() < 2:
                continue
            rho, rho_p = spearmanr(subset[predictor], subset[outcome])
            correlation_rows.append({
                "outcome": outcome,
                "predictor": predictor,
                "scope": "pooled_spearman",
                "n_items": int(len(subset)),
                "correlation": float(rho),
                "p_value": float(rho_p),
            })
            predictor_residual = _fixed_effect_residuals(subset, predictor, fixed_effect_columns)
            outcome_residual = _fixed_effect_residuals(subset, outcome, fixed_effect_columns)
            if np.std(predictor_residual) > 1e-12 and np.std(outcome_residual) > 1e-12:
                coefficient, probability = pearsonr(predictor_residual, outcome_residual)
                correlation_rows.append({
                    "outcome": outcome,
                    "predictor": predictor,
                    "scope": "fixed_effect_residual_pearson",
                    "n_items": int(len(subset)),
                    "correlation": float(coefficient),
                    "p_value": float(probability),
                })

    grouping = [column for column in ("run_id", "set") if column in data]
    if not grouping:
        grouping = ["set"]
    set_summary = (
        data.groupby(grouping, as_index=False)
        .agg(
            n_items=("item_key", "nunique"),
            mean_task_spread=("experiment_spread", "mean"),
            mean_generic_spread=("generic_spread", "mean"),
            mean_centroid_shift=("centroid_shift_cosine_distance", "mean"),
            mean_relative_shift=("relative_shift", "mean"),
            mean_item_recall=("item_recall", "mean"),
            mean_true_class_probability=("mean_true_class_probability", "mean"),
            mean_margin=("mean_margin", "mean"),
        )
        .sort_values(grouping)
    )
    return (
        pd.DataFrame(coefficient_rows),
        pd.DataFrame(model_rows),
        pd.DataFrame(correlation_rows),
        set_summary,
    )

def _target_window(sentence: str, item: str, radius: int = 110) -> str:
    pattern = re.compile(rf"(?<!\w){re.escape(str(item))}(?!\w)", flags=re.IGNORECASE)
    match = pattern.search(str(sentence))
    if match is None:
        return str(sentence).casefold()
    start = max(0, match.start() - radius)
    end = min(len(str(sentence)), match.end() + radius)
    return str(sentence)[start:end].casefold()


def _target_pattern(item: str) -> str:
    return rf"(?<!\w){re.escape(str(item))}(?!\w)"


def infer_number_subtype(sentence: str, item: str) -> tuple[str, str, str]:
    """Assign a transparent weak numerical-role label from nearby lexical cues."""
    window = _target_window(sentence, item)
    escaped = re.escape(str(item))
    rules: list[tuple[str, str, str]] = [
        ("age", "age_expression", rf"(?:aged?\s+{escaped}\b|\b{escaped}[\s-]+year[\s-]+old\b|\bage\s+{escaped}\b)"),
        ("percentage_rate", "percentage_or_rate", r"(?:%|per\s*cent|percent(?:age)?|basis\s+points?|interest\s+rate|inflation\s+rate)"),
        ("money", "currency_context", r"(?:[$£€¥]|\b(?:dollars?|pounds?|euros?|yen|yuan|rupees?|sterling)\b)"),
        ("date_time", "calendar_or_time", r"(?:\b(?:january|february|march|april|may|june|july|august|september|october|november|december|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\b(?:am|pm)\b|o'clock|\b(?:hours?|minutes?|seconds?)\b)"),
        ("score_result", "score_or_sport", r"(?:\b\d+\s*[-–:]\s*\d+\b|\b(?:match|game|score|scored|beat|defeated|won|lost|goals?|points?|sets?|innings?)\b)"),
        ("rank_ordinal", "rank_or_position", r"(?:#\s*\d+|\b(?:ranked?|ranking|seeded?|position|place|finished|finishing)\b|\b(?:no\.?|number)\s*\d+)"),
        ("version_identifier", "version_or_identifier", r"(?:\b(?:version|model|series|generation|gen|chapter|episode|section|route|flight|channel|windows|iphone)\b|\bv\s*\d+)"),
        ("measurement", "measurement_unit", r"(?:\b(?:km|kilometres?|kilometers?|miles?|metres?|meters?|cm|mm|kg|kilograms?|grams?|tonnes?|tons?|degrees?|celsius|fahrenheit|mb|gb|tb|mw|kw|mph|kph)\b)"),
    ]
    for subtype, rule, pattern in rules:
        if re.search(pattern, window, flags=re.IGNORECASE):
            return subtype, rule, "high"
    return "quantity_other", "fallback_numeric_context", "low"


def infer_person_subtype(sentence: str, item: str) -> tuple[str, str, str]:
    text = str(sentence)
    window = _target_window(text, item)
    target = _target_pattern(item)
    ambiguous = str(item).casefold() in {"mark", "bill", "will", "may", "rose", "grant", "faith", "hope"}
    rules = [
        ("quoted_speaker", "speech_reporting", rf"(?:{target}\s+(?:said|says|told|added|announced|warned|argued|claimed|wrote)|according\s+to\s+{target})"),
        ("office_holder", "title_or_office", rf"(?:\b(?:president|minister|prime minister|secretary|chief executive|ceo|chairman|chairwoman|director|manager|coach|professor|dr|sir|lord)\s+{target}|{target}\s*,?\s+(?:president|minister|chief executive|ceo|director|manager|coach))"),
        ("possessive_reference", "possessive_form", rf"{target}(?:'s|’s)"),
        ("recipient_patient", "recipient_or_patient", rf"(?:\b(?:to|against|from|with)\s+{target}\b|{target}\s+(?:was|were)\s+(?:appointed|arrested|defeated|injured|named|selected))"),
        ("human_agent", "agentive_human_verb", rf"{target}\s+(?:won|lost|scored|joined|left|became|made|led|played|signed|visited|met|called|launched|opened|returned|resigned|died|married)\b"),
    ]
    if ambiguous:
        lexical_patterns = {
            "mark": r"\b(?:mark|marks|marked|marking)\s+(?:the|a|an|of)|\b(?:high|low|full)\s+mark\b",
            "bill": r"\b(?:the|a)\s+bill\b|\bbill\s+(?:passed|would|will|aims|seeks)\b",
            "will": r"\bwill\s+(?:be|have|make|take|go|remain|continue|not)\b",
            "may": r"\bmay\s+(?:be|have|make|take|go|not|also)\b",
            "rose": r"\b(?:rose|roses)\s+(?:by|to|from)|\b(?:a|the)\s+rose\b",
            "grant": r"\b(?:grant|grants|granted|granting)\s+(?:the|a|permission|access)|\b(?:research|government)\s+grant\b",
            "faith": r"\b(?:religious|Christian|Muslim|public)\s+faith\b|\bfaith\s+in\b",
            "hope": r"\bhope\s+(?:to|that|for)|\b(?:new|little|no)\s+hope\b",
        }
        if re.search(lexical_patterns[str(item).casefold()], window, flags=re.IGNORECASE):
            return "non_person_lexical", "ambiguous_name_lexical_use", "high"
    for subtype, rule, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return subtype, rule, "high"
    return "other_person_context", "fallback_person_context", "low"


def infer_place_subtype(sentence: str, item: str) -> tuple[str, str, str]:
    text = str(sentence)
    target = _target_pattern(item)
    rules = [
        ("government_metonymy", "place_as_government_or_authority", rf"(?:{target}\s+(?:announced|said|warned|urged|agreed|rejected|approved|called|demanded|accused)|\b(?:government|officials?|authorities|leaders?)\s+in\s+{target})"),
        ("sports_representative", "place_as_team_or_representative", rf"(?:{target}\s+(?:beat|defeated|won|lost|drew|scored|face[sd]?)|(?:beat|defeated|against|versus|vs\.?|hosted)\s+{target})"),
        ("origin_destination", "movement_origin_or_destination", rf"(?:\b(?:to|from|into|towards?|via|between)\s+{target}\b|\b(?:flight|flights|travel|journey|route|arrived|departed|returned)\b.{{0,50}}{target})"),
        ("adjectival_modifier", "place_modifier", rf"(?:{target}[-\s](?:based|born|listed|headquartered)|{target}\s+(?:company|firm|bank|university|airport|office|market|stock exchange))"),
        ("event_location", "event_or_presence_location", rf"(?:\b(?:in|at|near|outside|inside|across)\s+{target}\b|\b(?:meeting|conference|summit|talks|event|protest|attack|held|staged)\b.{{0,60}}\b(?:in|at)\s+{target})"),
    ]
    for subtype, rule, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return subtype, rule, "high"
    return "other_place_context", "fallback_place_context", "low"


def infer_color_subtype(sentence: str, item: str) -> tuple[str, str, str]:
    text = str(sentence)
    target = _target_pattern(item)
    color = str(item).casefold()
    proper_name_patterns = {
        "red": r"\bred sea\b|\bred cross\b",
        "black": r"\bblack sea\b|\bblack friday\b",
        "white": r"\bwhite house\b|\bwhitehall\b",
        "green": r"\bgreen party\b|\bgreens\b|\bgreenpeace\b",
        "blue": r"\bblue nile\b|\bblue book\b",
        "orange": r"\borange county\b|\borange telecom\b",
    }
    if color in proper_name_patterns and re.search(proper_name_patterns[color], text, flags=re.IGNORECASE):
        return "proper_name_entity", "named_entity_phrase", "high"
    rules = [
        ("financial_idiom", "financial_colour_idiom", rf"(?:\bin\s+the\s+{target}\b|{target}\s+ink\b)"),
        ("warning_status", "warning_or_status_code", rf"(?:{target}\s+(?:alert|warning|level|status|card|flag|light)|(?:alert|warning|status|code)\s+(?:was|is|to)?\s*{target})"),
        ("political_symbolic", "political_or_group_symbolism", rf"(?:\b(?:party|parties|political|campaign|voters?|states?)\b.{{0,40}}{target}|{target}\s+(?:party|movement|coalition|state))"),
        ("figurative_idiom", "figurative_colour_expression", rf"(?:{target}\s+(?:market|economy|with envy|handed|tape|line|carpet|herring)|(?:out of|once in a)\s+(?:the\s+)?{target})"),
        ("literal_visual", "literal_visual_attribute", rf"(?:{target}\s+(?:shirt|dress|jacket|car|vehicle|hair|eyes?|sky|paint|wall|light|colour|color|uniform|flag|ball)|(?:painted|wearing|wore|turned|coloured|colored)\s+{target})"),
    ]
    for subtype, rule, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return subtype, rule, "high"
    return "other_color_context", "fallback_color_context", "low"


def infer_object_subtype(sentence: str, item: str) -> tuple[str, str, str]:
    text = str(sentence)
    target = _target_pattern(item)
    item_cf = str(item).casefold()
    special_rules = {
        "chair": ("institutional_role", "committee_or_academic_chair", rf"(?:{target}\s+of\s+(?:the\s+)?(?:committee|board|department)|(?:committee|board|department)\s+{target}|academic\s+{target})"),
        "table": ("information_representation", "data_or_document_table", rf"(?:{target}\s+(?:shows|lists|summarises|summarizes)|(?:shown|listed|reported)\s+in\s+(?:the\s+)?{target})"),
        "key": ("figurative_abstract", "key_as_importance_or_solution", rf"(?:{target}\s+(?:issue|factor|role|question|point|to)|(?:the|a)\s+{target}\s+to)"),
        "book": ("information_representation", "book_as_publication", rf"(?:{target}\s+(?:by|about|on)|(?:author|published|publication|novel)\b.{{0,40}}{target})"),
        "door": ("figurative_abstract", "door_as_opportunity", rf"(?:open(?:ed|ing)?\s+(?:the\s+)?{target}\s+to|close(?:d|ing)?\s+(?:the\s+)?{target}\s+on)"),
        "window": ("figurative_abstract", "window_as_time_or_opportunity", rf"(?:{target}\s+of\s+(?:opportunity|time)|transfer\s+{target})"),
        "clock": ("measurement_or_timekeeping", "clock_as_time_or_rate", rf"(?:against\s+the\s+{target}|{target}\s+(?:struck|showed)|clocked?\s+(?:at|in))"),
        "phone": ("communication_device", "telephone_communication", rf"(?:on\s+the\s+{target}|{target}\s+(?:call|calls|number|network)|(?:called|contacted)\s+by\s+{target})"),
    }
    if item_cf in special_rules:
        subtype, rule, pattern = special_rules[item_cf]
        if re.search(pattern, text, flags=re.IGNORECASE):
            return subtype, rule, "high"
    rules = [
        ("clothing_personal", "clothing_or_personal_item", rf"(?:{target}\s+(?:size|pocket|strap)|(?:wearing|wore|carried|packed|lost)\s+(?:a|the|his|her)?\s*{target})"),
        ("container_storage", "container_or_storage_role", rf"(?:{target}\s+of\s+|(?:in|into|inside|from)\s+(?:a|the)?\s*{target})"),
        ("tool_instrument", "tool_or_instrument_use", rf"(?:using\s+(?:a|the)?\s*{target}|with\s+(?:a|the)?\s*{target}|{target}\s+(?:was|is)\s+used)"),
        ("furniture_fixture", "furniture_or_fixture", rf"(?:sat\s+(?:on|in)\s+(?:a|the)?\s*{target}|(?:on|under|beside|next to)\s+(?:a|the)?\s*{target})"),
        ("transport", "transport_use", rf"(?:(?:rode|riding|cycled|travelled|traveled)\s+(?:on|by)?\s*(?:a|the)?\s*{target}|{target}\s+(?:lane|route|race))"),
    ]
    for subtype, rule, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return subtype, rule, "high"
    return "literal_object_other", "fallback_object_context", "low"


def infer_month_subtype(sentence: str, item: str) -> tuple[str, str, str]:
    text = str(sentence)
    target = _target_pattern(item)
    if str(item).casefold() == "may" and re.search(r"\bmay\s+(?:be|have|make|take|not|also|still)\b", text, flags=re.IGNORECASE):
        return "non_month_lexical", "may_modal_use", "high"
    if str(item).casefold() == "march" and re.search(r"\b(?:march|marched|marching)\s+(?:to|towards?|through|on)\b", text, flags=re.IGNORECASE):
        return "non_month_lexical", "march_verb_or_noun", "high"
    rules = [
        ("exact_calendar_date", "day_month_or_month_day", rf"(?:\b\d{{1,2}}\s+{target}\b|{target}\s+\d{{1,2}}\b)"),
        ("month_year", "month_with_year", rf"(?:{target}\s+(?:19|20)\d{{2}}|(?:19|20)\d{{2}}\s+{target})"),
        ("relative_period", "relative_month_period", rf"(?:last\s+{target}|next\s+{target}|since\s+{target}|until\s+{target}|by\s+{target}|in\s+{target})"),
        ("named_event_period", "event_or_reporting_period", rf"(?:{target}\s+(?:election|meeting|summit|deadline|launch|figures|sales|results)|(?:election|meeting|summit|deadline|launch|figures|sales|results)\s+in\s+{target})"),
    ]
    for subtype, rule, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return subtype, rule, "high"
    return "other_month_context", "fallback_month_context", "low"


def infer_semantic_subtype(set_name: str, sentence: str, item: str) -> tuple[str, str, str]:
    """Infer an auditable weak contextual-role label for one semantic set."""
    functions = {
        "numbers": infer_number_subtype,
        "people": infer_person_subtype,
        "places": infer_place_subtype,
        "colors": infer_color_subtype,
        "objects": infer_object_subtype,
        "months": infer_month_subtype,
    }
    function = functions.get(str(set_name))
    if function is None:
        return "unsupported", "unsupported_semantic_set", "low"
    return function(sentence, item)


def annotate_semantic_subtypes(
    frame: pd.DataFrame,
    semantic_sets: Sequence[str] | None = None,
    generic_domain: str = "generic",
    text_column: str = "sentence",
) -> pd.DataFrame:
    if "set" not in frame or text_column not in frame:
        return pd.DataFrame()
    requested = set(semantic_sets or ["people", "places", "numbers", "colors", "objects", "months"])
    mask = frame["set"].astype(str).isin(requested)
    if "domain" in frame:
        mask &= frame["domain"].astype(str).eq(generic_domain)
    records: list[dict[str, object]] = []
    for position in np.flatnonzero(mask.to_numpy()):
        row = frame.iloc[position]
        set_name = str(row["set"])
        subtype, rule, confidence = infer_semantic_subtype(set_name, row[text_column], str(row["item"]))
        if subtype == "unsupported":
            continue
        records.append({
            "row_position": int(position),
            "semantic_set": set_name,
            "set": set_name,
            "item": str(row["item"]),
            "canonical_item": row.get("canonical_item", ""),
            "context_id": row.get("context_id", ""),
            "sentence": row[text_column],
            "semantic_subtype": subtype,
            "annotation_rule": rule,
            "annotation_confidence": confidence,
        })
    return pd.DataFrame(records)


def evaluate_semantic_subtypes(
    annotations: pd.DataFrame,
    embeddings: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    min_class_contexts: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict weak contextual roles independently within each semantic set."""
    if annotations.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    embeddings = _normalise(embeddings)
    summary_rows: list[dict[str, object]] = []
    classification_rows: list[dict[str, object]] = []
    per_subtype_rows: list[dict[str, object]] = []

    for set_name, set_annotations in annotations.groupby("semantic_set", sort=True):
        for subtype, group in set_annotations.groupby("semantic_subtype", sort=True):
            positions = group["row_position"].astype(int).to_numpy()
            summary_rows.append({
                "semantic_set": set_name,
                "semantic_subtype": subtype,
                "contexts": len(group),
                "items": group["item"].nunique(),
                "context_spread": _spread(embeddings[positions]),
                "high_confidence_fraction": float(np.mean(group["annotation_confidence"].eq("high"))),
            })

        counts = set_annotations["semantic_subtype"].value_counts()
        retained = sorted(counts[counts >= min_class_contexts].index.tolist())
        selected = set_annotations[set_annotations["semantic_subtype"].isin(retained)].copy()
        if len(retained) < 2 or selected.empty:
            continue

        for protocol, group_column in (("unseen_contexts", "context_id"), ("unseen_items", "item")):
            y = selected["semantic_subtype"].astype(str).to_numpy()
            positions = selected["row_position"].astype(int).to_numpy()
            groups = selected[group_column].fillna("").astype(str).to_numpy()
            class_group_counts = selected.groupby("semantic_subtype")[group_column].nunique()
            splits = min(n_splits, int(class_group_counts.min())) if not class_group_counts.empty else 0
            if splits < 2:
                continue
            splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
            try:
                iterator = splitter.split(embeddings[positions], y, groups)
                for fold, (train, test) in enumerate(iterator, start=1):
                    y_train, y_test = y[train], y[test]
                    if set(retained) - set(np.unique(y_train)):
                        continue
                    model = LogisticRegression(max_iter=3000, class_weight="balanced")
                    model.fit(embeddings[positions[train]], y_train)
                    prediction = model.predict(embeddings[positions[test]])
                    overall, per_class, _ = _transfer_evaluation_rows(
                        y_test, prediction, retained, f"within_generic_{set_name}", protocol, str(fold), len(train)
                    )
                    overall["semantic_set"] = set_name
                    overall["annotation_scope"] = "weak_labels_all"
                    classification_rows.append(overall)
                    for row in per_class:
                        row["semantic_set"] = set_name
                        row["semantic_subtype"] = row.pop("set")
                        row["annotation_scope"] = "weak_labels_all"
                        per_subtype_rows.append(row)
            except ValueError:
                continue

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(["semantic_set", "contexts"], ascending=[True, False])
    classification = pd.DataFrame(classification_rows)
    per_subtype = pd.DataFrame(per_subtype_rows)
    if not classification.empty:
        classification = _append_mean_std(
            classification,
            ["semantic_set", "direction", "protocol", "n_classes", "chance_level", "annotation_scope"],
            ["n_train", "n_test", "accuracy", "balanced_accuracy", "macro_f1"],
        )
    if not per_subtype.empty:
        per_subtype = _append_mean_std(
            per_subtype,
            ["semantic_set", "direction", "protocol", "semantic_subtype", "annotation_scope"],
            ["support", "precision", "recall", "f1"],
        )
    return summary, classification, per_subtype


# Backwards-compatible numerical-only wrappers.
def annotate_number_subtypes(frame: pd.DataFrame, generic_domain: str = "generic", text_column: str = "sentence") -> pd.DataFrame:
    result = annotate_semantic_subtypes(frame, ["numbers"], generic_domain, text_column)
    if result.empty:
        return result
    return result.rename(columns={"semantic_subtype": "number_subtype"})


def evaluate_number_subtypes(
    annotations: pd.DataFrame,
    embeddings: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    min_class_contexts: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = annotations.rename(columns={"number_subtype": "semantic_subtype"}).copy()
    if not data.empty:
        data["semantic_set"] = "numbers"
    summary, classification, per_class = evaluate_semantic_subtypes(
        data, embeddings, n_splits=n_splits, seed=seed, min_class_contexts=min_class_contexts
    )
    if not summary.empty:
        summary = summary.drop(columns=["semantic_set"], errors="ignore").rename(columns={"semantic_subtype": "number_subtype"})
    if not classification.empty:
        classification = classification.drop(columns=["semantic_set"], errors="ignore")
    if not per_class.empty:
        per_class = per_class.drop(columns=["semantic_set"], errors="ignore").rename(columns={"semantic_subtype": "number_subtype"})
    return summary, classification, per_class

