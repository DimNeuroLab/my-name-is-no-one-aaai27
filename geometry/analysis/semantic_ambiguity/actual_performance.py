from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .datasets import DEFAULT_MAPS_ROOT, PROJECT_ROOT
from .multiple_hypotheses import analyse_multiple_hypotheses, candidate_feature_inventory

from .metrics import (
    _design_matrix,
    _ols_robust,
    _permuted_outcome,
    _r_squared,
    _safe_zscore,
)


NAMING_TO_SET = {
    "names_naming": "people",
    "random_naming": "numbers",
    "original_naming": "numbers",
    "optimal_naming": "numbers",
    "places_naming": "places",
}
SET_TO_NAMINGS = {
    "people": ("names_naming",),
    "numbers": ("random_naming", "original_naming", "optimal_naming"),
    "places": ("places_naming",),
}


def _csv_values(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]



def filter_actual_performance_conditions(
    frame: pd.DataFrame,
    models: Sequence[str] | str | None = None,
    strategies: Sequence[str] | str | None = None,
    graph_description_orders: Sequence[str] | str | None = None,
    output_formats: Sequence[str] | str | None = None,
    task_desc_ids: Sequence[str] | str | None = None,
    graph_namings: Sequence[str] | str | None = None,
    grid_sizes: Sequence[str] | str | None = None,
    depth_ids: Sequence[str] | str | None = None,
    require_shared_conditions: bool = False,
    shared_sets: Sequence[str] | str | None = None,
    match_grid_depth: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict behavioural rows to directly comparable experimental conditions.

    A performance condition is the exact combination of model, planning strategy,
    graph-description order, output format, and task-description identifier. Graph
    naming can be filtered explicitly (for example, people=names_naming and
    numbers=random_naming). When ``match_grid_depth`` is enabled, the matched
    condition additionally contains exact grid size and depth ID, so comparisons
    use the same graph dimensions and difficulty stratum. ``require_shared_conditions``
    then retains only matched condition strata observed in every requested set.
    """
    if frame.empty:
        return frame.copy(), pd.DataFrame()
    data = frame.copy()
    filters = {
        "model": _csv_values(models),
        "strategy": _csv_values(strategies),
        "graph_description_order": _csv_values(graph_description_orders),
        "output_format": _csv_values(output_formats),
        "task_desc_id": _csv_values(task_desc_ids),
        "graph_naming": _csv_values(graph_namings),
        "grid_size": _csv_values(grid_sizes),
        "depth_id": _csv_values(depth_ids),
    }
    for column, values in filters.items():
        if not values:
            continue
        if column not in data:
            raise ValueError(f"Cannot filter by {column!r}; column is absent.")
        available = set(data[column].dropna().astype(str))
        missing = sorted(set(values) - available)
        if missing:
            raise ValueError(
                f"Requested {column} values are absent: {missing}. "
                f"Available values include: {sorted(available)[:20]}"
            )
        data = data[data[column].astype(str).isin(values)].copy()

    if "performance_condition" not in data.columns:
        required = [
            "model", "strategy", "graph_description_order",
            "output_format", "task_desc_id",
        ]
        missing = [column for column in required if column not in data]
        if missing:
            raise ValueError(
                "Cannot construct performance_condition; missing columns: "
                + ", ".join(missing)
            )
        data["performance_condition"] = data[required].astype(str).agg("|".join, axis=1)

    if match_grid_depth:
        required_match = ["grid_size", "depth_id"]
        missing = [column for column in required_match if column not in data]
        if missing:
            raise ValueError(
                "--match-grid-depth requires exact strata columns: "
                + ", ".join(missing)
                + ". Re-run actual_performance with --stratify-grid-depth."
            )
        grid = data["grid_size"].fillna("<missing>").astype(str)
        depth_numeric = pd.to_numeric(data["depth_id"], errors="coerce")
        depth = depth_numeric.map(
            lambda value: str(int(value)) if pd.notna(value) and float(value).is_integer() else str(value)
        )
        depth = depth.where(depth_numeric.notna(), data["depth_id"].fillna("<missing>").astype(str))
        data["analysis_condition"] = (
            data["performance_condition"].astype(str)
            + "|grid=" + grid
            + "|depth=" + depth.astype(str)
        )
    else:
        data["analysis_condition"] = data["performance_condition"].astype(str)

    requested_sets = _csv_values(shared_sets)
    if not requested_sets and "set" in data:
        requested_sets = sorted(data["set"].dropna().astype(str).unique())
    if require_shared_conditions:
        if "set" not in data:
            raise ValueError("--require-shared-conditions requires a 'set' column.")
        if len(requested_sets) < 2:
            raise ValueError(
                "Shared-condition filtering requires at least two semantic sets."
            )
        data = data[data["set"].astype(str).isin(requested_sets)].copy()
        coverage = (
            data.groupby("analysis_condition", as_index=False)
            .agg(
                observed_sets=("set", lambda values: ",".join(sorted(set(map(str, values))))),
                n_sets=("set", lambda values: len(set(map(str, values)))),
                rows=("set", "size"),
                items=("item", "nunique") if "item" in data else ("set", "size"),
                decisions=("n_decisions", "sum") if "n_decisions" in data else ("set", "size"),
            )
        )
        expected = set(requested_sets)
        shared = coverage[
            coverage["observed_sets"].map(lambda value: set(str(value).split(",")) == expected)
        ]["analysis_condition"]
        data = data[data["analysis_condition"].isin(shared)].copy()
    else:
        if data.empty:
            coverage = pd.DataFrame()
        else:
            coverage = (
                data.groupby("analysis_condition", as_index=False)
                .agg(
                    observed_sets=("set", lambda values: ",".join(sorted(set(map(str, values)))))
                    if "set" in data else ("analysis_condition", "size"),
                    n_sets=("set", "nunique") if "set" in data else ("analysis_condition", "size"),
                    rows=("analysis_condition", "size"),
                    items=("item", "nunique") if "item" in data else ("analysis_condition", "size"),
                    decisions=("n_decisions", "sum") if "n_decisions" in data else ("analysis_condition", "size"),
                )
            )

    if not data.empty:
        sort_columns = [
            column for column in ("set", "item", "analysis_condition") if column in data
        ]
        data = data.sort_values(sort_columns).reset_index(drop=True)
    return data, coverage.reset_index(drop=True)


def _parse_literal(value, default):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if isinstance(value, type(default)):
        return value
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null"}:
        return default
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, type(default)):
                return parsed
        except Exception:
            continue
    return default


def _as_int_list(value) -> list[int]:
    parsed = _parse_literal(value, [])
    result: list[int] = []
    for item in parsed:
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            continue
    return result


def _as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes", "y", "success"}


def _grid_node_count(value) -> float:
    text = str(value or "")
    import re
    match = re.search(r"X(\d+)Y(\d+)", text, flags=re.IGNORECASE)
    if not match:
        return float("nan")
    return float(int(match.group(1)) * int(match.group(2)))




def _normalised_levenshtein(left: str, right: str) -> float:
    """Return edit distance divided by the longer string length."""
    left = str(left)
    right = str(right)
    if left == right:
        return 0.0
    if not left:
        return 1.0 if right else 0.0
    if not right:
        return 1.0
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (char_left != char_right)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return float(previous[-1] / max(len(left), len(right), 1))


def _surface_features(label: str, all_labels: Sequence[str]) -> dict[str, float]:
    text = str(label)
    alpha = sum(char.isalpha() for char in text)
    digits = sum(char.isdigit() for char in text)
    nonspace = [char.casefold() for char in text if not char.isspace()]
    vowels = sum(char in "aeiou" for char in text.casefold())
    others = [str(value) for value in all_labels if str(value) != text]
    edit_distances = [_normalised_levenshtein(text.casefold(), other.casefold()) for other in others]
    numeric_value = pd.to_numeric(pd.Series([text]), errors="coerce").iloc[0]
    other_numeric = pd.to_numeric(pd.Series(others), errors="coerce").dropna().to_numpy(dtype=float)
    min_numeric_gap = (
        float(np.min(np.abs(other_numeric - float(numeric_value))))
        if pd.notna(numeric_value) and len(other_numeric)
        else np.nan
    )
    return {
        "label_char_length": float(len(text)),
        "label_word_count": float(len(re.findall(r"\S+", text))),
        "label_alpha_count": float(alpha),
        "label_digit_count": float(digits),
        "label_unique_char_ratio": float(len(set(nonspace)) / len(nonspace)) if nonspace else np.nan,
        "label_vowel_ratio": float(vowels / alpha) if alpha else np.nan,
        "label_is_multiword": float(len(re.findall(r"\S+", text)) > 1),
        "label_min_normalised_edit_distance": float(min(edit_distances)) if edit_distances else np.nan,
        "label_max_edit_similarity": float(1.0 - min(edit_distances)) if edit_distances else np.nan,
        "label_mean_normalised_edit_distance": float(np.mean(edit_distances)) if edit_distances else np.nan,
        "label_numeric_value": float(numeric_value) if pd.notna(numeric_value) else np.nan,
        "label_log_numeric_value": float(np.log1p(abs(float(numeric_value)))) if pd.notna(numeric_value) else np.nan,
        "label_min_numeric_gap": min_numeric_gap,
    }


def _sorted_values(values: Sequence[object]) -> list[object]:
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=lambda value: str(value))


def _graph_description_from_json(
    data: dict[str, object],
    graph_description_order: str,
    graph_naming: str,
    task_desc_id: str,
) -> str:
    """Reconstruct the variable task content without importing DSPy.

    This mirrors ``GraphDescriber``. The fixed ChatAdapter boilerplate is omitted;
    condition fixed effects absorb that constant component.
    """
    nodes = list(data.get("nodes", []) or [])
    node_ids = [node.get("ID") for node in nodes]
    rewards = [node.get("ID") for node in nodes if int(node.get("reward", 0) or 0) == 1]
    start = data.get("start")
    adjacency: dict[object, list[object]] = {node_id: [] for node_id in node_ids}
    for edge in list(data.get("links", []) or []):
        source = edge.get("SOURCE")
        target = edge.get("TARGET")
        adjacency.setdefault(source, []).append(target)
        adjacency.setdefault(target, []).append(source)
    mapping = dict(data.get("optimal_node_mapping", {}) or {})
    optimal_path = list(data.get("optimal_path", []) or [])

    def map_order(value: object) -> tuple[float, str]:
        raw = mapping.get(str(value), mapping.get(value))
        numeric = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
        return (float(numeric) if pd.notna(numeric) else float("inf"), str(value))

    if graph_description_order.startswith("optimal_ordered_nodes"):
        node_ids = sorted(node_ids, key=map_order)
        rewards = sorted(rewards, key=map_order)
    else:
        if graph_naming == "optimal_naming":
            import random
            node_ids = list(node_ids)
            random.Random(42).shuffle(node_ids)
        else:
            node_ids = _sorted_values(node_ids)
        rewards = _sorted_values(rewards)

    if graph_description_order.endswith("optimal_ordered_edges"):
        successor = {
            optimal_path[index]: optimal_path[index + 1]
            for index in range(max(0, len(optimal_path) - 1))
        }
        for node_id in list(adjacency):
            neighbours = list(adjacency[node_id])
            preferred = successor.get(node_id)
            first = [preferred] if preferred in neighbours else []
            remaining = [value for value in neighbours if value != preferred]
            adjacency[node_id] = first + sorted(remaining, key=map_order)
    else:
        for node_id in list(adjacency):
            adjacency[node_id] = _sorted_values(adjacency[node_id])

    all_nodes = ", ".join(map(str, node_ids))
    reward_text = ", ".join(map(str, rewards))
    try:
        incident_style = int(str(task_desc_id)) % 2 == 1
    except ValueError:
        incident_style = False
    lines = [
        f"G describes a graph among nodes {all_nodes}.",
        "",
        f"Start Node: {start}",
        f"Reward Nodes: {reward_text}",
        "",
        "In this graph:" if incident_style else "The edges in G are:",
    ]
    for node_id in node_ids:
        neighbours = adjacency.get(node_id, [])
        neighbour_text = ", ".join(map(str, neighbours))
        if incident_style:
            noun = "node" if len(neighbours) == 1 else "nodes"
            lines.append(f"Node {node_id} is connected to {noun} {neighbour_text}.")
        else:
            lines.append(f"{node_id}: [{neighbour_text}]")
    return "\n".join(lines)


def _text_length_features(prefix: str, text: str) -> dict[str, float]:
    words = re.findall(r"\S+", str(text))
    characters = len(str(text))
    return {
        f"{prefix}_chars": float(characters),
        f"{prefix}_words": float(len(words)),
        # This is a dependency-free approximation, not an exact GPT tokenizer count.
        f"{prefix}_estimated_tokens": float(max(1, math.ceil(characters / 4.0))),
        f"{prefix}_lines": float(str(text).count("\n") + 1 if text else 0),
    }




def _word_count_before(text: str, character_index: int) -> int:
    """Count whitespace-delimited words strictly before a character offset."""
    return len(re.findall(r"\S+", str(text)[: max(0, int(character_index))]))


def _exact_label_pattern(label: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(str(label))}(?!\w)")


def _line_offsets(lines: Sequence[str]) -> list[int]:
    offsets: list[int] = []
    cursor = 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line) + 1
    return offsets


def _definition_line_index(lines: Sequence[str], label: str) -> int | None:
    escaped = re.escape(str(label))
    patterns = (
        re.compile(rf"^\s*Node\s+{escaped}\s+is\s+connected\b", re.IGNORECASE),
        re.compile(rf"^\s*{escaped}\s*:\s*\[", re.IGNORECASE),
    )
    for index, line in enumerate(lines):
        if any(pattern.search(str(line)) for pattern in patterns):
            return index
    return None


def _prompt_repetition_and_relevance_features(
    graph_text: str,
    label: str,
    labels: Sequence[str],
    neighbours: Sequence[str],
) -> dict[str, float]:
    """Describe focal-label repetition and unrelated prompt load.

    ``before_definition`` refers to the graph prefix ending immediately before
    the focal node's own adjacency line. ``Unrelated`` graph content is defined
    conservatively as lines that mention neither the focal label nor any of its
    one-hop neighbours. These are static prompt features, not inferred latent
    relevance judgements.
    """
    text = str(graph_text)
    lines = text.splitlines()
    offsets = _line_offsets(lines)
    graph_words = max(1, len(re.findall(r"\S+", text)))
    pattern = _exact_label_pattern(label)
    matches = list(pattern.finditer(text))
    mention_word_positions = [_word_count_before(text, match.start()) for match in matches]

    definition_index = _definition_line_index(lines, label)
    if definition_index is None:
        definition_start = len(text)
        prefix_lines = list(range(len(lines)))
    else:
        definition_start = offsets[definition_index]
        prefix_lines = list(range(definition_index))
    prefix_words = _word_count_before(text, definition_start)
    prior_occurrences = sum(match.start() < definition_start for match in matches)

    local_labels = {str(label), *(str(value) for value in neighbours)}
    local_patterns = [_exact_label_pattern(value) for value in sorted(local_labels)]
    all_label_patterns = {
        str(value): _exact_label_pattern(str(value)) for value in labels
    }

    relevant_line_indices: set[int] = set()
    for index, line in enumerate(lines):
        if any(pattern.search(line) for pattern in local_patterns):
            relevant_line_indices.add(index)
    relevant_words = sum(
        len(re.findall(r"\S+", lines[index])) for index in relevant_line_indices
    )
    unrelated_words = max(0, graph_words - relevant_words)

    unrelated_prefix_words = 0
    unrelated_prefix_lines = 0
    distractor_prefix_labels: set[str] = set()
    for index in prefix_lines:
        line = lines[index]
        is_relevant = index in relevant_line_indices
        if not is_relevant:
            unrelated_prefix_lines += 1
            unrelated_prefix_words += len(re.findall(r"\S+", line))
        for other_label, other_pattern in all_label_patterns.items():
            if other_label not in local_labels and other_pattern.search(line):
                distractor_prefix_labels.add(other_label)

    gaps = [
        max(0.0, float(right - left - 1))
        for left, right in zip(mention_word_positions, mention_word_positions[1:])
    ]
    first_position = mention_word_positions[0] / graph_words if mention_word_positions else np.nan
    last_position = mention_word_positions[-1] / graph_words if mention_word_positions else np.nan
    span = (
        float(mention_word_positions[-1] - mention_word_positions[0])
        if len(mention_word_positions) >= 2 else 0.0
    )
    return {
        "label_prompt_repetitions": float(max(0, len(matches) - 1)),
        "label_prior_occurrences_before_definition": float(prior_occurrences),
        "label_prior_repetitions_before_definition": float(max(0, prior_occurrences - 1)),
        "label_repeat_density_per_100_words": float(100.0 * len(matches) / graph_words),
        "label_mean_intermention_gap_words": float(np.mean(gaps)) if gaps else 0.0,
        "label_max_intermention_gap_words": float(np.max(gaps)) if gaps else 0.0,
        "label_mention_span_words": span,
        "label_first_position_word_fraction": float(first_position) if pd.notna(first_position) else np.nan,
        "label_last_position_word_fraction": float(last_position) if pd.notna(last_position) else np.nan,
        "label_prefix_words_before_definition": float(prefix_words),
        "label_local_relevant_graph_words": float(relevant_words),
        "label_local_relevant_graph_fraction": float(relevant_words / graph_words),
        "label_unrelated_graph_words": float(unrelated_words),
        "label_unrelated_graph_fraction": float(unrelated_words / graph_words),
        "label_unrelated_prefix_words_before_definition": float(unrelated_prefix_words),
        "label_unrelated_prefix_lines_before_definition": float(unrelated_prefix_lines),
        "label_distractor_labels_before_definition": float(len(distractor_prefix_labels)),
        "label_one_hop_neighbour_count": float(len(set(map(str, neighbours)))),
    }


def _path_prefix_features(
    path: Sequence[int],
    decision_index: int,
    origin_node: int,
    node_meta: dict[int, dict[str, object]],
) -> dict[str, float]:
    """Summarise reconstructed path history before an observed decision.

    These are behavioural-prefix features reconstructed from the submitted path;
    they are not claimed to be an incremental prompt shown to the model.
    """
    index = max(0, int(decision_index))
    prior = list(path[:index])
    unique_prior = set(prior)
    repetitions = max(0, len(prior) - len(unique_prior))
    neighbours = set(node_meta.get(origin_node, {}).get("node_neighbour_ids", ()) or ())
    unrelated = sum(
        1 for value in prior if value != origin_node and value not in neighbours
    )
    return {
        "prior_path_nodes": float(len(prior)),
        "prior_unique_path_nodes": float(len(unique_prior)),
        "prior_path_repetition_count": float(repetitions),
        "prior_path_repetition_fraction": float(repetitions / max(len(prior), 1)),
        "prior_focal_visits": float(sum(value == origin_node for value in prior)),
        "prior_unrelated_path_nodes": float(unrelated),
        "prior_unrelated_path_fraction": float(unrelated / max(len(prior), 1)),
    }

def _task_description_text(project_root: Path, task_desc_id: str) -> str:
    path = project_root / "experiment" / "task" / "task_descriptions.yaml"
    if not path.exists():
        return ""
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return str(data.get(str(task_desc_id), ""))
    except Exception:
        return ""


def _prompt_and_label_features(
    map_path: Path,
    metadata: dict[str, str],
    project_root: Path,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}
    graph_text = _graph_description_from_json(
        data,
        metadata.get("graph_description_order", "sorted_nodes_sorted_edges"),
        metadata.get("graph_naming", "random_naming"),
        metadata.get("task_desc_id", "0"),
    )
    task_text = _task_description_text(project_root, metadata.get("task_desc_id", "0"))
    input_text = task_text + "\n\n" + graph_text
    context_features = {
        **_text_length_features("graph_description", graph_text),
        **_text_length_features("task_description", task_text),
        **_text_length_features("input_context", input_text),
    }
    labels = [str(node.get("ID")) for node in list(data.get("nodes", []) or [])]
    adjacency: dict[str, set[str]] = {label: set() for label in labels}
    for link in list(data.get("links", []) or []):
        source = str(link.get("SOURCE"))
        target = str(link.get("TARGET"))
        if source in adjacency and target in adjacency:
            adjacency[source].add(target)
            adjacency[target].add(source)

    item_features: dict[str, dict[str, float]] = {}
    for label in labels:
        pattern = _exact_label_pattern(label)
        matches = list(pattern.finditer(graph_text))
        surface = _surface_features(label, labels)
        surface.update({
            "label_prompt_occurrences": float(len(matches)),
            "label_first_position_fraction": (
                float(matches[0].start() / max(len(graph_text), 1)) if matches else np.nan
            ),
            "label_last_position_fraction": (
                float(matches[-1].start() / max(len(graph_text), 1)) if matches else np.nan
            ),
        })
        surface.update(
            _prompt_repetition_and_relevance_features(
                graph_text, label, labels, sorted(adjacency.get(label, set()))
            )
        )
        item_features[label] = surface
    return context_features, item_features


LABEL_FEATURE_COLUMNS = (
    "label_char_length", "label_word_count", "label_alpha_count",
    "label_digit_count", "label_unique_char_ratio", "label_vowel_ratio",
    "label_is_multiword", "label_min_normalised_edit_distance",
    "label_max_edit_similarity", "label_mean_normalised_edit_distance",
    "label_numeric_value", "label_log_numeric_value", "label_min_numeric_gap",
    "label_prompt_occurrences", "label_prompt_repetitions",
    "label_prior_occurrences_before_definition",
    "label_prior_repetitions_before_definition",
    "label_repeat_density_per_100_words",
    "label_mean_intermention_gap_words", "label_max_intermention_gap_words",
    "label_mention_span_words",
    "label_first_position_fraction", "label_last_position_fraction",
    "label_first_position_word_fraction", "label_last_position_word_fraction",
    "label_prefix_words_before_definition",
    "label_local_relevant_graph_words", "label_local_relevant_graph_fraction",
    "label_unrelated_graph_words", "label_unrelated_graph_fraction",
    "label_unrelated_prefix_words_before_definition",
    "label_unrelated_prefix_lines_before_definition",
    "label_distractor_labels_before_definition",
    "label_one_hop_neighbour_count",
)


def _label_feature_values(meta: dict[str, object]) -> dict[str, object]:
    return {column: meta.get(column, np.nan) for column in LABEL_FEATURE_COLUMNS}


def _first_column(frame: pd.DataFrame, names: Sequence[str]) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def _infer_graph_naming(path: Path) -> str | None:
    parts = set(path.parts)
    for naming in NAMING_TO_SET:
        if naming in parts:
            return naming
    return None


def _resolve_result_file(value: str, project_root: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _analysis_path_for_result(result_path: Path) -> Path | None:
    direct = result_path.with_name(f"path_analysis_{result_path.name}")
    if direct.exists():
        return direct
    if result_path.name.startswith("results"):
        stem_suffix = result_path.stem[len("results"):]
        candidate = result_path.with_name(f"path_analysis_results{stem_suffix}{result_path.suffix}")
        if candidate.exists():
            return candidate
    candidates = sorted(
        result_path.parent.glob("path_analysis_results*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _path_metadata(path: Path) -> dict[str, str]:
    parts = list(path.parts)
    metadata = {
        "model": "unknown",
        "strategy": "unknown",
        "graph_naming": _infer_graph_naming(path) or "unknown",
        "graph_description_order": "unknown",
        "output_format": "unknown",
        "task_desc_id": "unknown",
    }
    try:
        index = parts.index("results")
        tail = parts[index + 1 :]
        if len(tail) >= 7:
            metadata.update({
                "model": tail[0],
                "strategy": tail[1],
                "graph_naming": tail[2],
                "graph_description_order": tail[3],
                "output_format": tail[4],
                "task_desc_id": tail[5],
            })
    except ValueError:
        pass
    metadata["performance_condition"] = "|".join([
        metadata["model"], metadata["strategy"], metadata["graph_description_order"],
        metadata["output_format"], metadata["task_desc_id"],
    ])
    return metadata


def discover_performance_files(
    contexts: pd.DataFrame | None,
    project_root: str | Path = PROJECT_ROOT,
    results_root: str | Path | None = None,
    base_sets: Sequence[str] = ("people", "numbers"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discover analysed ThinkAhead result files associated with actual naming runs.

    Context caches are used only to discover the source result files. Behavioural
    outcomes come from sibling ``path_analysis_results*.csv`` files, never from
    counterfactual sentences.
    """
    project_root = Path(project_root).expanduser().resolve()
    requested_sets = set(_csv_values(base_sets))
    candidates: list[dict[str, object]] = []

    if contexts is not None and not contexts.empty and "result_file" in contexts:
        subset = contexts.copy()
        if "base_set" in subset:
            subset = subset[subset["base_set"].astype(str).isin(requested_sets)]
        for value in subset["result_file"].dropna().astype(str).unique():
            if not value.strip():
                continue
            raw_path = _resolve_result_file(value, project_root)
            naming = _infer_graph_naming(raw_path)
            semantic_set = NAMING_TO_SET.get(naming or "")
            if semantic_set not in requested_sets:
                continue
            analysis_path = _analysis_path_for_result(raw_path)
            candidates.append({
                "semantic_set": semantic_set,
                "graph_naming": naming,
                "result_file": str(raw_path),
                "analysis_file": str(analysis_path) if analysis_path else "",
                "discovery_source": "contexts_cache",
                "status": "ok" if analysis_path and analysis_path.exists() else "missing_analysis",
            })

    if results_root is not None:
        root = Path(results_root).expanduser().resolve()
        by_directory: dict[Path, list[Path]] = {}
        for analysis_path in root.rglob("path_analysis_results*.csv"):
            by_directory.setdefault(analysis_path.parent, []).append(analysis_path)
        for directory, paths in sorted(by_directory.items(), key=lambda pair: str(pair[0])):
            canonical = directory / "path_analysis_results.csv"
            if canonical in paths:
                selected_paths = [canonical]
            else:
                selected_paths = [max(paths, key=lambda path: path.stat().st_mtime)]
            for analysis_path in selected_paths:
                naming = _infer_graph_naming(analysis_path)
                semantic_set = NAMING_TO_SET.get(naming or "")
                if semantic_set not in requested_sets:
                    continue
                candidates.append({
                    "semantic_set": semantic_set,
                    "graph_naming": naming,
                    "result_file": "",
                    "analysis_file": str(analysis_path.resolve()),
                    "discovery_source": "results_root",
                    "status": "ok",
                })

    inventory = pd.DataFrame(candidates)
    if inventory.empty:
        return inventory, inventory.copy()
    inventory = inventory.drop_duplicates(["analysis_file", "semantic_set"], keep="first")
    usable = inventory[
        inventory["status"].eq("ok") & inventory["analysis_file"].astype(str).str.len().gt(0)
    ].copy()
    return usable.reset_index(drop=True), inventory.reset_index(drop=True)


def _load_display_mapping(
    map_path: Path,
    metadata: dict[str, str] | None = None,
    project_root: Path | None = None,
) -> tuple[dict[int, str], dict[int, dict[str, object]], dict[str, float]]:
    data = json.loads(map_path.read_text(encoding="utf-8"))
    mapping = data.get("optimal_node_mapping", {})
    inverse: dict[int, str] = {}
    if isinstance(mapping, dict):
        for display, underlying in mapping.items():
            try:
                inverse[int(underlying)] = str(display)
            except (TypeError, ValueError):
                continue
    # Fallback for maps whose displayed IDs are already original integer IDs.
    if not inverse:
        for node in data.get("nodes", []):
            try:
                node_id = int(node.get("ID"))
            except (TypeError, ValueError):
                continue
            inverse[node_id] = str(node.get("ID"))

    node_meta: dict[int, dict[str, object]] = {}
    displayed_nodes = {str(node.get("ID")): node for node in data.get("nodes", [])}
    links = data.get("links", [])
    degree_by_display: dict[str, int] = {}
    neighbours_by_display: dict[str, set[str]] = {display: set() for display in displayed_nodes}
    for link in links:
        source = str(link.get("SOURCE"))
        target = str(link.get("TARGET"))
        degree_by_display[source] = degree_by_display.get(source, 0) + 1
        degree_by_display[target] = degree_by_display.get(target, 0) + 1
        neighbours_by_display.setdefault(source, set()).add(target)
        neighbours_by_display.setdefault(target, set()).add(source)
    display_to_underlying = {display: underlying for underlying, display in inverse.items()}
    for underlying, display in inverse.items():
        node = displayed_nodes.get(display, {})
        neighbour_ids = tuple(
            sorted(
                display_to_underlying[value]
                for value in neighbours_by_display.get(display, set())
                if value in display_to_underlying
            )
        )
        node_meta[underlying] = {
            "display_item": display,
            "node_reward": int(node.get("reward", 0) or 0),
            "node_degree": int(degree_by_display.get(display, 0)),
            "node_x": node.get("X", np.nan),
            "node_y": node.get("Y", np.nan),
            "node_neighbour_ids": neighbour_ids,
        }
    context_features: dict[str, float] = {}
    item_features: dict[str, dict[str, float]] = {}
    if metadata is not None and project_root is not None:
        context_features, item_features = _prompt_and_label_features(
            map_path, metadata, project_root
        )
    for underlying, display in inverse.items():
        node_meta.setdefault(underlying, {}).update(item_features.get(str(display), {}))
    return inverse, node_meta, context_features


def _trial_id_from_row(row: pd.Series, trial_column: str) -> str:
    return str(row.get(trial_column, "")).strip()


def _extract_first_failure_decisions(
    row: pd.Series,
    mapping: dict[int, str],
    node_meta: dict[int, dict[str, object]],
    metadata: dict[str, str],
    analysis_file: Path,
    row_index: int,
    context_features: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    original_column = next(
        (name for name in ("original_path", "original_path_provided", "path") if name in row.index),
        None,
    )
    valid_column = next(
        (name for name in ("valid_path_segment", "valid_path") if name in row.index),
        None,
    )
    if original_column is None or valid_column is None:
        return []
    original = _as_int_list(row.get(original_column))
    valid = _as_int_list(row.get(valid_column))
    solvable = _as_int_list(row.get("path_until_mistake"))
    success = _as_bool(row.get("task_completed_successfully"))
    reward_nodes = set(_as_int_list(row.get("all_reward_nodes_on_map")))
    completion_path_length = len(valid)
    if success and reward_nodes:
        collected: set[int] = set()
        for position, node in enumerate(valid):
            if node in reward_nodes:
                collected.add(node)
            if reward_nodes.issubset(collected):
                completion_path_length = position + 1
                valid = valid[:completion_path_length]
                break
    reward_pct = pd.to_numeric(
        pd.Series([row.get("percentage_total_rewards_collected_in_valid_segment")]),
        errors="coerce",
    ).iloc[0]
    reward_fraction = float(reward_pct / 100.0) if pd.notna(reward_pct) else np.nan
    trial_column = next(
        (name for name in ("TrialID", "trialID", "trial_id") if name in row.index),
        None,
    )
    if trial_column is None:
        return []
    trial_id = _trial_id_from_row(row, trial_column)
    trial_instance = f"{analysis_file.resolve()}::{row_index}"
    row_run = str(row.get("run", row_index))
    outcome_label = str(row.get("label", ""))
    error_details = _parse_literal(row.get("error_details"), {})
    error_type = str(error_details.get("type", "")) if isinstance(error_details, dict) else ""

    base = {
        **metadata,
        **(context_features or {}),
        "semantic_set": NAMING_TO_SET.get(metadata.get("graph_naming", ""), "unknown"),
        "analysis_file": str(analysis_file.resolve()),
        "analysis_row": int(row_index),
        "row_run": row_run,
        "trial_id": trial_id,
        "trial_instance": trial_instance,
        "grid_size": str(row.get("grid_size", "")),
        "depth_id": row.get("depth_id", np.nan),
        "total_rewards": row.get("total_rewards_on_map_count", np.nan),
        "trial_reward_fraction": reward_fraction,
        "trial_success": float(success),
        "path_length": len(original),
        "valid_path_length": len(valid),
        "completion_path_length": completion_path_length,
        "outcome_label": outcome_label,
        "error_type": error_type,
    }

    decisions: list[dict[str, object]] = []
    # A wrong starting node is itself an actual task error.
    if not valid and original:
        selected = original[0]
        item = mapping.get(selected)
        if item is None:
            return []
        meta = node_meta.get(selected, {})
        decisions.append({
            **base,
            "decision_index": 0,
            "decision_type": "wrong_start",
            "origin_node": selected,
            "target_node": np.nan,
            "item": item,
            "target_item": "",
            "planning_decision_correct": 0.0,
            "structurally_valid": 0.0,
            "preserves_full_solvability": np.nan,
            "is_first_failure": 1.0,
            "failure_type": "wrong_start",
            "origin_is_reward": meta.get("node_reward", np.nan),
            "origin_degree": meta.get("node_degree", np.nan),
            "origin_x": meta.get("node_x", np.nan),
            "origin_y": meta.get("node_y", np.nan),
            **_label_feature_values(meta),
            **_path_prefix_features(original, 0, selected, node_meta),
            "target_is_reward": np.nan,
            "target_degree": np.nan,
            "target_x": np.nan,
            "target_y": np.nan,
        })
        return decisions

    if not valid:
        return []

    strategic_failure_index: int | None = None
    if not success and solvable and len(solvable) < len(valid):
        # The move from valid[k-1] to valid[k] is the first move after the
        # last prefix from which every remaining reward was collectable.
        strategic_failure_index = max(0, len(solvable) - 1)

    valid_transition_count = max(0, len(valid) - 1)
    stop_after_index = valid_transition_count - 1
    if strategic_failure_index is not None:
        stop_after_index = min(stop_after_index, strategic_failure_index)

    for index in range(valid_transition_count):
        if index > stop_after_index:
            break
        origin, target = valid[index], valid[index + 1]
        item = mapping.get(origin)
        target_item = mapping.get(target)
        if item is None:
            continue
        is_failure = strategic_failure_index is not None and index == strategic_failure_index
        origin_meta = node_meta.get(origin, {})
        target_meta = node_meta.get(target, {})
        decisions.append({
            **base,
            "decision_index": int(index),
            "decision_type": "move",
            "origin_node": origin,
            "target_node": target,
            "item": item,
            "target_item": target_item or "",
            "planning_decision_correct": float(not is_failure),
            "structurally_valid": 1.0,
            "preserves_full_solvability": float(not is_failure),
            "is_first_failure": float(is_failure),
            "failure_type": "strategic_unsolvable_move" if is_failure else "",
            "origin_is_reward": origin_meta.get("node_reward", np.nan),
            "origin_degree": origin_meta.get("node_degree", np.nan),
            "origin_x": origin_meta.get("node_x", np.nan),
            "origin_y": origin_meta.get("node_y", np.nan),
            **_label_feature_values(origin_meta),
            **_path_prefix_features(valid, index, origin, node_meta),
            "target_is_reward": target_meta.get("node_reward", np.nan),
            "target_degree": target_meta.get("node_degree", np.nan),
            "target_x": target_meta.get("node_x", np.nan),
            "target_y": target_meta.get("node_y", np.nan),
        })

    if success or strategic_failure_index is not None:
        return decisions

    # Structural error after the valid segment.
    if len(original) > len(valid):
        origin = valid[-1]
        target = original[len(valid)]
        item = mapping.get(origin)
        if item is not None:
            origin_meta = node_meta.get(origin, {})
            target_meta = node_meta.get(target, {})
            decisions.append({
                **base,
                "decision_index": int(len(valid) - 1),
                "decision_type": "invalid_move",
                "origin_node": origin,
                "target_node": target,
                "item": item,
                "target_item": mapping.get(target, ""),
                "planning_decision_correct": 0.0,
                "structurally_valid": 0.0,
                "preserves_full_solvability": np.nan,
                "is_first_failure": 1.0,
                "failure_type": error_type or "structural_invalid_move",
                "origin_is_reward": origin_meta.get("node_reward", np.nan),
                "origin_degree": origin_meta.get("node_degree", np.nan),
                "origin_x": origin_meta.get("node_x", np.nan),
                "origin_y": origin_meta.get("node_y", np.nan),
                **_label_feature_values(origin_meta),
                **_path_prefix_features(valid, len(valid) - 1, origin, node_meta),
                "target_is_reward": target_meta.get("node_reward", np.nan),
                "target_degree": target_meta.get("node_degree", np.nan),
                "target_x": target_meta.get("node_x", np.nan),
                "target_y": target_meta.get("node_y", np.nan),
            })
        return decisions

    # A valid but incomplete path that remains solvable represents a premature stop.
    origin = valid[-1]
    item = mapping.get(origin)
    if item is not None:
        origin_meta = node_meta.get(origin, {})
        decisions.append({
            **base,
            "decision_index": int(len(valid) - 1),
            "decision_type": "premature_stop",
            "origin_node": origin,
            "target_node": np.nan,
            "item": item,
            "target_item": "",
            "planning_decision_correct": 0.0,
            "structurally_valid": np.nan,
            "preserves_full_solvability": 0.0,
            "is_first_failure": 1.0,
            "failure_type": "premature_stop",
            "origin_is_reward": origin_meta.get("node_reward", np.nan),
            "origin_degree": origin_meta.get("node_degree", np.nan),
            "origin_x": origin_meta.get("node_x", np.nan),
            "origin_y": origin_meta.get("node_y", np.nan),
            **_label_feature_values(origin_meta),
            **_path_prefix_features(valid, len(valid) - 1, origin, node_meta),
            "target_is_reward": np.nan,
            "target_degree": np.nan,
            "target_x": np.nan,
            "target_y": np.nan,
        })
    return decisions


def extract_actual_thinkahead_decisions(
    file_inventory: pd.DataFrame,
    maps_root: str | Path = DEFAULT_MAPS_ROOT,
    project_root: str | Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    maps_root = Path(maps_root).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()
    decisions: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    map_cache: dict[
        tuple[str, str, str, str],
        tuple[dict[int, str], dict[int, dict[str, object]], dict[str, float]],
    ] = {}

    for _, file_row in file_inventory.iterrows():
        analysis_path = Path(str(file_row["analysis_file"])).expanduser().resolve()
        naming = str(file_row.get("graph_naming", "")) or (_infer_graph_naming(analysis_path) or "")
        semantic_set = NAMING_TO_SET.get(naming)
        audit = {
            "analysis_file": str(analysis_path),
            "graph_naming": naming,
            "semantic_set": semantic_set or "unknown",
            "rows": 0,
            "decisions": 0,
            "maps_missing": 0,
            "rows_skipped": 0,
            "status": "ok",
        }
        try:
            frame = pd.read_csv(analysis_path, low_memory=False)
        except Exception as exc:
            audit["status"] = f"read_error:{type(exc).__name__}"
            audit_rows.append(audit)
            continue
        audit["rows"] = len(frame)
        metadata = _path_metadata(analysis_path)
        metadata["graph_naming"] = naming
        metadata["semantic_set"] = semantic_set or "unknown"
        trial_column = _first_column(frame, ("TrialID", "trialID", "trial_id"))
        if trial_column is None:
            audit["status"] = "missing_trial_column"
            audit_rows.append(audit)
            continue

        for row_index, row in frame.iterrows():
            trial_id = _trial_id_from_row(row, trial_column)
            key = (
                naming, trial_id,
                metadata.get("graph_description_order", "unknown"),
                metadata.get("task_desc_id", "unknown"),
            )
            if key not in map_cache:
                map_path = maps_root / naming / f"{trial_id}.json"
                if not map_path.exists():
                    map_cache[key] = ({}, {}, {})
                else:
                    try:
                        map_cache[key] = _load_display_mapping(
                            map_path, metadata=metadata, project_root=project_root
                        )
                    except Exception:
                        map_cache[key] = ({}, {}, {})
            mapping, node_meta, context_features = map_cache[key]
            if not mapping:
                audit["maps_missing"] += 1
                continue
            extracted = _extract_first_failure_decisions(
                row, mapping, node_meta, metadata, analysis_path, int(row_index),
                context_features=context_features,
            )
            if not extracted:
                audit["rows_skipped"] += 1
                continue
            decisions.extend(extracted)
            audit["decisions"] += len(extracted)
        audit_rows.append(audit)

    decision_frame = pd.DataFrame(decisions)
    if not decision_frame.empty:
        decision_frame["set"] = decision_frame["semantic_set"].astype(str)
        decision_frame["item"] = decision_frame["item"].astype(str)
        decision_frame["item_key"] = decision_frame["set"] + "::" + decision_frame["item"]
        decision_frame["decision_id"] = (
            decision_frame["trial_instance"].astype(str)
            + "::"
            + decision_frame["decision_index"].astype(str)
            + "::"
            + decision_frame["decision_type"].astype(str)
        )
        decision_frame = decision_frame.sort_values(
            ["set", "performance_condition", "trial_instance", "decision_index"]
        ).reset_index(drop=True)
    return decision_frame, pd.DataFrame(audit_rows)


def aggregate_actual_item_performance(
    decisions: pd.DataFrame,
    geometry: pd.DataFrame,
    min_decisions: int = 5,
    stratify_grid_depth: bool = False,
) -> pd.DataFrame:
    if decisions.empty or geometry.empty:
        return pd.DataFrame()
    decisions = decisions.copy()
    decisions["set"] = decisions["set"].astype(str)
    decisions["item"] = decisions["item"].astype(str)
    decisions["item_key"] = decisions["set"] + "::" + decisions["item"]
    geometry = geometry.copy()
    geometry["set"] = geometry["set"].astype(str)
    geometry["item"] = geometry["item"].astype(str)
    group_columns = [
        "set", "item", "item_key", "performance_condition", "model", "strategy",
        "graph_naming", "graph_description_order", "output_format", "task_desc_id",
    ]
    if stratify_grid_depth:
        group_columns.extend(["grid_size", "depth_id"])
    rows: list[dict[str, object]] = []
    for keys, group in decisions.groupby(group_columns, dropna=False, sort=True):
        key_values = dict(zip(group_columns, keys))
        structural = pd.to_numeric(group["structurally_valid"], errors="coerce").dropna()
        solvability = pd.to_numeric(group["preserves_full_solvability"], errors="coerce").dropna()
        trial_rows = group.drop_duplicates("trial_instance")
        failure_counts = group["failure_type"].fillna("").astype(str).value_counts()
        row = {
            **key_values,
            "n_decisions": int(len(group)),
            "n_trials": int(group["trial_instance"].nunique()),
            "planning_decision_accuracy": float(group["planning_decision_correct"].mean()),
            "first_failure_rate": float(group["is_first_failure"].mean()),
            "structural_validity_rate": float(structural.mean()) if len(structural) else np.nan,
            "solvability_preservation_rate": float(solvability.mean()) if len(solvability) else np.nan,
            "mean_reward_fraction": float(trial_rows["trial_reward_fraction"].mean()),
            "task_success_rate": float(trial_rows["trial_success"].mean()),
            "premature_stop_fraction": float(failure_counts.get("premature_stop", 0) / len(group)),
            "strategic_failure_fraction": float(failure_counts.get("strategic_unsolvable_move", 0) / len(group)),
            "structural_failure_fraction": float(
                group["decision_type"].eq("invalid_move").sum() / len(group)
            ),
            "mean_origin_degree": float(pd.to_numeric(group["origin_degree"], errors="coerce").mean()),
            "origin_reward_fraction": float(pd.to_numeric(group["origin_is_reward"], errors="coerce").mean()),
            "mean_origin_x": float(pd.to_numeric(group.get("origin_x"), errors="coerce").mean()),
            "mean_origin_y": float(pd.to_numeric(group.get("origin_y"), errors="coerce").mean()),
            "mean_decision_index": float(pd.to_numeric(group["decision_index"], errors="coerce").mean()),
            "mean_grid_nodes": float(group["grid_size"].map(_grid_node_count).mean()),
            "mean_depth_id": float(pd.to_numeric(group["depth_id"], errors="coerce").mean()),
            "mean_total_rewards": float(pd.to_numeric(group["total_rewards"], errors="coerce").mean()),
        }
        aggregate_feature_columns = [
            "input_context_chars", "input_context_words", "input_context_estimated_tokens",
            "input_context_lines", "graph_description_chars", "graph_description_words",
            "graph_description_estimated_tokens", "task_description_chars",
            "task_description_words", "task_description_estimated_tokens",
            "prior_path_nodes", "prior_unique_path_nodes",
            "prior_path_repetition_count", "prior_path_repetition_fraction",
            "prior_focal_visits", "prior_unrelated_path_nodes",
            "prior_unrelated_path_fraction",
            *LABEL_FEATURE_COLUMNS,
        ]
        for feature_column in aggregate_feature_columns:
            if feature_column in group:
                numeric_feature = pd.to_numeric(group[feature_column], errors="coerce")
                row[f"mean_{feature_column}"] = float(numeric_feature.mean())
                if feature_column in {
                    "prior_path_repetition_count", "prior_focal_visits",
                    "prior_unrelated_path_nodes",
                }:
                    row[f"max_{feature_column}"] = float(numeric_feature.max())
        rows.append(row)
    result = pd.DataFrame(rows)
    result = result[result["n_decisions"] >= int(min_decisions)].copy()
    if result.empty:
        return result
    result = result.merge(geometry, on=["set", "item"], how="inner", validate="many_to_one")
    if result.empty:
        return result
    result["relative_shift"] = (
        result["centroid_shift_cosine_distance"]
        / result["generic_spread"].replace(0, np.nan)
    )
    result["generic_minus_task_spread"] = result["generic_spread"] - result["experiment_spread"]
    return result.sort_values(["set", "item", "performance_condition"]).reset_index(drop=True)


def _actual_model_specs(control_terms: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    controls = tuple(control_terms)
    return [
        ("shift_only_controls", ("z_shift",) + controls),
        ("shift_spread_controls", ("z_shift", "z_generic_spread") + controls),
        (
            "shift_spread_interaction_controls",
            ("z_shift", "z_generic_spread", "z_shift_x_spread") + controls,
        ),
        ("relative_shift_controls", ("z_relative_shift",) + controls),
        ("energy_distance_controls", ("z_energy_distance",) + controls),
    ]


def analyse_actual_geometry_performance(
    item_condition: pd.DataFrame,
    fixed_effect_columns: Sequence[str] = ("set", "performance_condition"),
    cluster_column: str | None = "item_key",
    permutations: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Relate representation geometry to actual ThinkAhead behavioural outcomes.

    The primary outcome is ``planning_decision_accuracy``: whether each observed
    action preserved structural validity and the possibility of collecting all
    remaining rewards, with premature termination counted as an error. Rows are
    item-by-experimental-condition aggregates, and inference clusters repeated
    observations by semantic item.
    """
    required = {
        "set", "item", "item_key", "planning_decision_accuracy",
        "mean_reward_fraction", "task_success_rate", "centroid_shift_cosine_distance",
        "generic_spread", "experiment_spread", "relative_shift",
    }
    if item_condition.empty or not required.issubset(item_condition.columns):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    data = item_condition.copy().reset_index(drop=True)
    data["z_shift"] = _safe_zscore(data["centroid_shift_cosine_distance"])
    data["z_generic_spread"] = _safe_zscore(data["generic_spread"])
    data["z_relative_shift"] = _safe_zscore(data["relative_shift"])
    data["z_energy_distance"] = _safe_zscore(
        data.get("cosine_energy_distance", pd.Series(np.nan, index=data.index))
    )
    data["z_shift_x_spread"] = data["z_shift"] * data["z_generic_spread"]
    control_columns = [
        "mean_origin_degree", "origin_reward_fraction", "mean_origin_x",
        "mean_origin_y", "mean_decision_index", "mean_grid_nodes", "mean_depth_id",
        "mean_total_rewards",
    ]
    control_terms: list[str] = []
    for column in control_columns:
        if column in data and pd.to_numeric(data[column], errors="coerce").notna().any():
            term = f"z_{column}"
            # Mean-impute missing structural controls after standardisation.
            # Zero is the observed-sample mean on the z scale, so this avoids
            # dropping behavioural rows while keeping the geometry coefficients
            # interpretable conditional on typical graph exposure.
            data[term] = _safe_zscore(data[column]).fillna(0.0)
            if float(data[term].std(ddof=0)) > 1e-12:
                control_terms.append(term)

    outcomes = [
        "planning_decision_accuracy",
        "mean_reward_fraction",
        "task_success_rate",
    ]
    if "solvability_preservation_rate" in data:
        outcomes.append("solvability_preservation_rate")
    complete = [
        "z_shift", "z_generic_spread", "z_relative_shift",
        "centroid_shift_cosine_distance", "generic_spread",
    ]
    data = data.dropna(subset=complete).reset_index(drop=True)
    if len(data) < 8:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    coefficients: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    fixed_effect_columns = tuple(column for column in fixed_effect_columns if column in data)
    def r_squared_precomputed(y_values: np.ndarray, x_values: np.ndarray, x_pinv: np.ndarray) -> float:
        fitted = x_values @ (x_pinv @ y_values)
        residual = y_values - fitted
        total = float(np.sum((y_values - np.mean(y_values)) ** 2))
        return 1.0 - float(np.sum(residual ** 2)) / total if total > 0 else float("nan")

    for outcome in outcomes:
        subset = data.dropna(subset=[outcome]).reset_index(drop=True)
        if len(subset) < 8:
            continue
        y = pd.to_numeric(subset[outcome], errors="coerce").to_numpy(dtype=float)
        local_cluster = (
            subset[cluster_column].astype(str).to_numpy()
            if cluster_column and cluster_column in subset
            else None
        )
        baseline_x, _ = _design_matrix(subset, control_terms, fixed_effect_columns)
        baseline_pinv = np.linalg.pinv(baseline_x)
        baseline_r2 = r_squared_precomputed(y, baseline_x, baseline_pinv)

        fitted_models: list[dict[str, object]] = []
        for model_name, terms in _actual_model_specs(control_terms):
            if any(term not in subset or subset[term].isna().all() for term in terms):
                continue
            x, names = _design_matrix(subset, terms, fixed_effect_columns)
            beta, se, statistic, p_value, ci, diagnostics = _ols_robust(y, x, local_cluster)
            delta_r2 = diagnostics["r_squared"] - baseline_r2
            fitted_models.append({
                "model_name": model_name,
                "x": x,
                "x_pinv": np.linalg.pinv(x),
                "names": names,
                "beta": beta,
                "se": se,
                "statistic": statistic,
                "p_value": p_value,
                "ci": ci,
                "diagnostics": diagnostics,
                "delta_r2": delta_r2,
                "permutation_exceed": 0,
            })

        # Use the same block-preserving outcome permutations for all nested
        # geometry models. Design-matrix pseudoinverses are cached, avoiding an
        # expensive decomposition for every permutation/model combination.
        permutation_count = max(0, int(permutations))
        for _ in range(permutation_count):
            permuted = _permuted_outcome(
                subset,
                outcome,
                rng,
                within_set=True,
                cluster_column=cluster_column if cluster_column in subset else None,
                order_column="analysis_condition" if "analysis_condition" in subset else ("performance_condition" if "performance_condition" in subset else None),
            )
            null_baseline = r_squared_precomputed(permuted, baseline_x, baseline_pinv)
            for fitted_model in fitted_models:
                null_full = r_squared_precomputed(
                    permuted,
                    fitted_model["x"],
                    fitted_model["x_pinv"],
                )
                if null_full - null_baseline >= fitted_model["delta_r2"]:
                    fitted_model["permutation_exceed"] += 1

        for fitted_model in fitted_models:
            model_name = str(fitted_model["model_name"])
            names = fitted_model["names"]
            beta = fitted_model["beta"]
            se = fitted_model["se"]
            statistic = fitted_model["statistic"]
            p_value = fitted_model["p_value"]
            ci = fitted_model["ci"]
            diagnostics = fitted_model["diagnostics"]
            delta_r2 = float(fitted_model["delta_r2"])
            permutation_p = (
                (1 + int(fitted_model["permutation_exceed"])) / (permutation_count + 1)
                if permutation_count > 0
                else np.nan
            )
            model_rows.append({
                "outcome": outcome,
                "model": model_name,
                "n_rows": int(len(subset)),
                "n_items": int(subset["item_key"].nunique()),
                "n_conditions": int(subset.get("analysis_condition", subset.get("performance_condition", pd.Series("all", index=subset.index))).nunique()),
                "r_squared": diagnostics["r_squared"],
                "adjusted_r_squared": diagnostics["adjusted_r_squared"],
                "baseline_r_squared": baseline_r2,
                "delta_r_squared": delta_r2,
                "geometry_permutation_p": permutation_p,
                "rmse": diagnostics["rmse"],
                "covariance_type": diagnostics["covariance_type"],
                "n_clusters": diagnostics["n_clusters"],
                "fixed_effects": ",".join(fixed_effect_columns),
                "structural_controls": ",".join(control_terms),
            })
            for index, name in enumerate(names):
                coefficients.append({
                    "outcome": outcome,
                    "model": model_name,
                    "term": name,
                    "coefficient": beta[index],
                    "robust_se": se[index],
                    "t_statistic": statistic[index],
                    "p_value": p_value[index],
                    "ci_95_low": ci[index, 0],
                    "ci_95_high": ci[index, 1],
                    "n_rows": int(len(subset)),
                    "n_items": int(subset["item_key"].nunique()),
                    "covariance_type": diagnostics["covariance_type"],
                    "fixed_effects": ",".join(fixed_effect_columns),
                    "structural_controls": ",".join(control_terms),
                })

    correlation_rows: list[dict[str, object]] = []
    for outcome in outcomes:
        if outcome not in data:
            continue
        subset = data.dropna(subset=[outcome]).reset_index(drop=True)
        if len(subset) < 4:
            continue
        for predictor in (
            "centroid_shift_cosine_distance", "generic_spread", "relative_shift",
            "cosine_energy_distance", "cross_domain_knn_mixing",
        ):
            if predictor not in subset or subset[predictor].isna().all():
                continue
            paired = subset.dropna(subset=[predictor, outcome]).reset_index(drop=True)
            if len(paired) < 4:
                continue
            control_x, _ = _design_matrix(paired, control_terms, fixed_effect_columns)
            outcome_values = pd.to_numeric(paired[outcome], errors="coerce").to_numpy(dtype=float)
            predictor_values = pd.to_numeric(paired[predictor], errors="coerce").to_numpy(dtype=float)
            residual_y_local = outcome_values - control_x @ (np.linalg.pinv(control_x) @ outcome_values)
            residual_x = predictor_values - control_x @ (np.linalg.pinv(control_x) @ predictor_values)
            if np.std(residual_x) <= 1e-12 or np.std(residual_y_local) <= 1e-12:
                pearson = np.nan
            else:
                pearson = float(np.corrcoef(residual_x, residual_y_local)[0, 1])
            rank_x = pd.Series(residual_x).rank().to_numpy()
            rank_y = pd.Series(residual_y_local).rank().to_numpy()
            spearman = (
                float(np.corrcoef(rank_x, rank_y)[0, 1])
                if np.std(rank_x) > 1e-12 and np.std(rank_y) > 1e-12
                else np.nan
            )
            correlation_rows.append({
                "outcome": outcome,
                "predictor": predictor,
                "partial_pearson": pearson,
                "partial_spearman": spearman,
                "n_rows": int(len(paired)),
                "fixed_effects": ",".join(fixed_effect_columns),
                "structural_controls": ",".join(control_terms),
            })

    condition_column = (
        "analysis_condition" if "analysis_condition" in data.columns else "performance_condition"
    )
    summary = (
        data.groupby("set", as_index=False)
        .agg(
            n_items=("item", "nunique"),
            item_condition_rows=("item", "size"),
            shared_conditions=(condition_column, "nunique")
            if condition_column in data else ("item", "size"),
            decisions=("n_decisions", "sum"),
            item_trial_exposures=("n_trials", "sum"),
            planning_decision_accuracy=("planning_decision_accuracy", "mean"),
            mean_reward_fraction=("mean_reward_fraction", "mean"),
            task_success_rate=("task_success_rate", "mean"),
            generic_spread=("generic_spread", "mean"),
            centroid_shift=("centroid_shift_cosine_distance", "mean"),
            relative_shift=("relative_shift", "mean"),
        )
    )
    if condition_column in data and "n_decisions" in data:
        condition_data = data.copy()
        condition_data["estimated_correct_decisions"] = (
            pd.to_numeric(condition_data["planning_decision_accuracy"], errors="coerce")
            * pd.to_numeric(condition_data["n_decisions"], errors="coerce")
        )
        condition_set = (
            condition_data.groupby(["set", condition_column], as_index=False)
            .agg(
                estimated_correct_decisions=("estimated_correct_decisions", "sum"),
                condition_decisions=("n_decisions", "sum"),
            )
        )
        condition_set["condition_accuracy"] = (
            condition_set["estimated_correct_decisions"]
            / condition_set["condition_decisions"].replace(0, np.nan)
        )
        condition_balanced = (
            condition_set.groupby("set", as_index=False)
            .agg(
                condition_balanced_planning_accuracy=("condition_accuracy", "mean"),
                condition_accuracy_sd=("condition_accuracy", "std"),
            )
        )
        decision_weighted = (
            condition_set.groupby("set", as_index=False)
            .agg(
                estimated_correct_decisions=("estimated_correct_decisions", "sum"),
                total_condition_decisions=("condition_decisions", "sum"),
            )
        )
        decision_weighted["decision_weighted_planning_accuracy"] = (
            decision_weighted["estimated_correct_decisions"]
            / decision_weighted["total_condition_decisions"].replace(0, np.nan)
        )
        summary = summary.merge(condition_balanced, on="set", how="left")
        summary = summary.merge(
            decision_weighted[["set", "decision_weighted_planning_accuracy"]],
            on="set",
            how="left",
        )
    return (
        pd.DataFrame(coefficients),
        pd.DataFrame(model_rows),
        pd.DataFrame(correlation_rows),
        summary,
    )


def run_actual_performance_analysis(
    contexts_cache: str | Path | None,
    geometry_file: str | Path,
    output_dir: str | Path,
    base_sets: Sequence[str],
    project_root: str | Path = PROJECT_ROOT,
    maps_root: str | Path = DEFAULT_MAPS_ROOT,
    results_root: str | Path | None = None,
    min_decisions: int = 5,
    permutations: int = 1000,
    seed: int = 42,
    models: Sequence[str] | str | None = None,
    strategies: Sequence[str] | str | None = None,
    graph_description_orders: Sequence[str] | str | None = None,
    output_formats: Sequence[str] | str | None = None,
    task_desc_ids: Sequence[str] | str | None = None,
    graph_namings: Sequence[str] | str | None = None,
    grid_sizes: Sequence[str] | str | None = None,
    depth_ids: Sequence[str] | str | None = None,
    stratify_grid_depth: bool = False,
    jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    contexts = (
        pd.read_csv(Path(contexts_cache).expanduser(), low_memory=False)
        if contexts_cache is not None
        else None
    )
    geometry = pd.read_csv(Path(geometry_file).expanduser(), low_memory=False)
    requested_sets = _csv_values(base_sets)
    geometry = geometry[geometry["set"].astype(str).isin(requested_sets)].copy()
    usable, discovery = discover_performance_files(
        contexts,
        project_root=project_root,
        results_root=results_root,
        base_sets=requested_sets,
    )
    requested_namings = _csv_values(graph_namings)
    if not usable.empty:
        path_metadata = usable["analysis_file"].map(lambda value: _path_metadata(Path(str(value))))
        for column in (
            "model", "strategy", "graph_naming", "graph_description_order",
            "output_format", "task_desc_id", "performance_condition",
        ):
            usable[column] = path_metadata.map(lambda metadata: metadata.get(column, "unknown"))
        prefilters = {
            "model": _csv_values(models),
            "strategy": _csv_values(strategies),
            "graph_naming": requested_namings,
            "graph_description_order": _csv_values(graph_description_orders),
            "output_format": _csv_values(output_formats),
            "task_desc_id": _csv_values(task_desc_ids),
        }
        for column, values in prefilters.items():
            if not values:
                continue
            available = sorted(usable[column].dropna().astype(str).unique())
            missing = sorted(set(values) - set(available))
            if missing:
                raise ValueError(
                    f"Requested {column} values are absent: {missing}. "
                    f"Available values: {available}"
                )
            usable = usable[usable[column].astype(str).isin(values)].copy()
    decisions, audit = extract_actual_thinkahead_decisions(
        usable, maps_root=maps_root, project_root=project_root
    )
    item_condition = aggregate_actual_item_performance(
        decisions, geometry, min_decisions=min_decisions,
        stratify_grid_depth=stratify_grid_depth,
    )
    item_condition, condition_coverage = filter_actual_performance_conditions(
        item_condition,
        models=models,
        strategies=strategies,
        graph_description_orders=graph_description_orders,
        output_formats=output_formats,
        task_desc_ids=task_desc_ids,
        graph_namings=graph_namings,
        grid_sizes=grid_sizes,
        depth_ids=depth_ids,
        match_grid_depth=stratify_grid_depth,
    )
    coefficients, model_results, correlations, summary = analyse_actual_geometry_performance(
        item_condition,
        fixed_effect_columns=("set", "analysis_condition"),
        cluster_column="item_key",
        permutations=permutations,
        seed=seed,
    )
    hypothesis_coefficients, hypothesis_models, hypothesis_correlations, hypothesis_ranking = (
        analyse_multiple_hypotheses(
            item_condition,
            fixed_effect_columns=("set", "analysis_condition"),
            cluster_column="item_key",
            permutations=permutations,
            seed=seed,
            jobs=jobs,
        )
    )
    feature_inventory = candidate_feature_inventory(item_condition)
    outputs = {
        "actual_thinkahead_file_discovery.csv": discovery,
        "actual_thinkahead_file_audit.csv": audit,
        "actual_thinkahead_decisions.csv": decisions,
        "actual_thinkahead_item_condition_performance.csv": item_condition,
        "actual_thinkahead_geometry_regression.csv": coefficients,
        "actual_thinkahead_geometry_models.csv": model_results,
        "actual_thinkahead_condition_coverage.csv": condition_coverage,
        "actual_thinkahead_geometry_correlations.csv": correlations,
        "actual_thinkahead_set_summary.csv": summary,
        "actual_thinkahead_hypothesis_regression.csv": hypothesis_coefficients,
        "actual_thinkahead_hypothesis_models.csv": hypothesis_models,
        "actual_thinkahead_hypothesis_correlations.csv": hypothesis_correlations,
        "actual_thinkahead_hypothesis_ranking.csv": hypothesis_ranking,
        "actual_thinkahead_candidate_feature_inventory.csv": feature_inventory,
    }
    for filename, frame in outputs.items():
        if frame is not None and not frame.empty:
            frame.to_csv(output_dir / filename, index=False)
    metadata = {
        "contexts_cache": str(Path(contexts_cache).expanduser()) if contexts_cache else None,
        "geometry_file": str(Path(geometry_file).expanduser()),
        "project_root": str(Path(project_root).expanduser()),
        "maps_root": str(Path(maps_root).expanduser()),
        "results_root": str(Path(results_root).expanduser()) if results_root else None,
        "base_sets": requested_sets,
        "min_decisions": int(min_decisions),
        "permutations": int(permutations),
        "seed": int(seed),
        "parallel_jobs": int(jobs),
        "condition_filters": {
            "models": _csv_values(models),
            "strategies": _csv_values(strategies),
            "graph_description_orders": _csv_values(graph_description_orders),
            "output_formats": _csv_values(output_formats),
            "task_desc_ids": _csv_values(task_desc_ids),
            "graph_namings": _csv_values(graph_namings),
            "grid_sizes": _csv_values(grid_sizes),
            "depth_ids": _csv_values(depth_ids),
            "stratify_grid_depth": bool(stratify_grid_depth),
        },
        "primary_outcome": "planning_decision_accuracy",
        "behavioural_scope": "actual saved ThinkAhead runs only; no counterfactual behaviour",
    }
    (output_dir / "actual_thinkahead_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Relate task–generic embedding geometry to actual ThinkAhead planning "
            "performance from saved path-analysis files."
        )
    )
    parser.add_argument("--contexts-cache", type=Path)
    parser.add_argument("--geometry-file", type=Path, required=True)
    parser.add_argument("--base-sets", default="people,numbers")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--maps-root", type=Path, default=DEFAULT_MAPS_ROOT)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--min-decisions", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", help="Comma-separated exact model identifiers to retain.")
    parser.add_argument("--strategies", help="Comma-separated exact planning strategies to retain.")
    parser.add_argument("--graph-description-orders", help="Comma-separated graph-description orders to retain.")
    parser.add_argument("--output-formats", help="Comma-separated output formats to retain.")
    parser.add_argument("--task-desc-ids", help="Comma-separated task-description identifiers to retain.")
    parser.add_argument(
        "--graph-namings",
        help=(
            "Comma-separated exact graph naming schemes to retain, such as "
            "names_naming or random_naming."
        ),
    )
    parser.add_argument("--grid-sizes", help="Comma-separated exact grid sizes to retain, such as X5Y5,X6Y6.")
    parser.add_argument("--depth-ids", help="Comma-separated exact depth/difficulty IDs to retain.")
    parser.add_argument(
        "--stratify-grid-depth",
        action="store_true",
        help=(
            "Aggregate behaviour separately for each exact grid_size × depth_id "
            "stratum, enabling matched dimension/difficulty analysis."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel worker count for permutation tests; use -1 for all CPU cores.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.contexts_cache is None and args.results_root is None:
        raise ValueError("Pass --contexts-cache, --results-root, or both.")
    outputs = run_actual_performance_analysis(
        contexts_cache=args.contexts_cache,
        geometry_file=args.geometry_file,
        output_dir=args.output_dir,
        base_sets=_csv_values(args.base_sets),
        project_root=args.project_root,
        maps_root=args.maps_root,
        results_root=args.results_root,
        min_decisions=args.min_decisions,
        permutations=args.permutations,
        seed=args.seed,
        models=args.models,
        strategies=args.strategies,
        graph_description_orders=args.graph_description_orders,
        output_formats=args.output_formats,
        task_desc_ids=args.task_desc_ids,
        graph_namings=args.graph_namings,
        grid_sizes=args.grid_sizes,
        depth_ids=args.depth_ids,
        stratify_grid_depth=args.stratify_grid_depth,
        jobs=args.jobs,
    )
    item_condition = outputs["actual_thinkahead_item_condition_performance.csv"]
    if item_condition.empty:
        print("[actual-performance] No item-level behavioural rows were produced.")
        print("Inspect actual_thinkahead_file_discovery.csv and actual_thinkahead_file_audit.csv.")
        return
    print("[actual-performance] Behavioural item-condition inventory:")
    print(
        item_condition.groupby("set", as_index=False)
        .agg(items=("item", "nunique"), rows=("item", "size"), decisions=("n_decisions", "sum"))
        .to_string(index=False)
    )
    models = outputs["actual_thinkahead_geometry_models.csv"]
    primary = models[
        models["outcome"].eq("planning_decision_accuracy")
        & models["model"].isin([
            "shift_spread_interaction_controls",
            "relative_shift_controls",
        ])
    ] if not models.empty else pd.DataFrame()
    if not primary.empty:
        print("[actual-performance] Primary geometry models:")
        print(primary[[
            "model", "n_rows", "n_items", "r_squared", "delta_r_squared",
            "geometry_permutation_p", "covariance_type",
        ]].to_string(index=False))
    print(f"[actual-performance] Results written to {Path(args.output_dir).expanduser().resolve()}")


if __name__ == "__main__":
    main()
