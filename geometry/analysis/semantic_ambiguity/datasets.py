from __future__ import annotations

import csv
import hashlib
import json
import re
import random
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABEL_SETS = Path(__file__).with_name("label_sets.json")
DEFAULT_MAPS_ROOT = PROJECT_ROOT / "experiment" / "task" / "thinkahead_maps" / "exp_maps"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]+|\(?\d{1,3}[.)]|[A-Za-z][.)])\s+")


def load_label_sets(
    path: str | Path = DEFAULT_LABEL_SETS,
    selected_sets: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """Load semantic label sets.

    Sets may have different cardinalities. This is intentional: months has twelve
    natural labels, while the other bundled sets cover all 51 possible node IDs.
    Matched counterfactual analyses can restrict all sets to their common canonical
    item range.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Label-set file must contain a non-empty JSON object.")
    data: dict[str, list[str]] = {}
    for key, values in raw.items():
        labels = [str(value).strip() for value in values]
        if not labels or any(not value for value in labels):
            raise ValueError(f"Label set {key!r} is empty or contains a blank label.")
        folded = [value.casefold() for value in labels]
        if len(folded) != len(set(folded)):
            raise ValueError(f"Label set {key!r} contains duplicate labels.")
        data[str(key)] = labels
    if selected_sets is not None:
        requested = [str(value).strip() for value in selected_sets if str(value).strip()]
        missing = [value for value in requested if value not in data]
        if missing:
            raise ValueError(
                f"Unknown label sets {missing}; available sets are {sorted(data)}."
            )
        data = {key: data[key] for key in requested}
    return data


@lru_cache(maxsize=4096)
def _pattern(label: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(str(label))}(?!\w)", re.IGNORECASE)


@lru_cache(maxsize=256)
def _union_pattern(labels: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(label) for label in sorted(set(labels), key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


def _contains(text: str, label: str) -> bool:
    return bool(_pattern(label).search(text))


def _replace(text: str, labels: Sequence[str], replacement: str) -> str:
    values = tuple(str(value) for value in labels)
    if not values:
        return text
    return _union_pattern(values).sub(replacement, text)


def _make_row(
    *,
    set_name: str,
    item: str,
    canonical_item: int | str,
    sentence: str,
    all_labels: Sequence[str],
    source: str,
    domain: str,
    role: str,
    trial_id: str = "",
    result_file: str = "",
    graph_naming: str = "",
    match_id: str = "",
    context_id: str = "",
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "set": set_name,
        "item": str(item),
        "canonical_item": canonical_item,
        "sentence": sentence.strip(),
        "masked_target": _replace(sentence, [str(item)], "[TARGET]"),
        "masked_all": _replace(sentence, all_labels, "[NODE]"),
        "source": source,
        "domain": domain,
        "role": role,
        "trial_id": trial_id,
        "result_file": result_file,
        "graph_naming": graph_naming,
        "match_id": match_id,
        "context_id": context_id or match_id,
    }
    if metadata:
        row.update(metadata)
    return row


def _load_original_maps(maps_root: str | Path | None = None, max_maps: int | None = None):
    root = Path(maps_root) if maps_root else DEFAULT_MAPS_ROOT
    original = root / "original_naming" if (root / "original_naming").exists() else root
    paths = sorted(original.glob("*.json"))
    if max_maps is not None:
        paths = paths[:max_maps]
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            yield path.stem, json.load(handle)


def _adjacency(data: Mapping[str, object]) -> dict[int, list[int]]:
    nodes = [int(node["ID"]) for node in data["nodes"]]
    adjacency = {node: [] for node in nodes}
    for edge in data["links"]:
        source, target = int(edge["SOURCE"]), int(edge["TARGET"])
        adjacency[source].append(target)
        adjacency[target].append(source)
    return {node: sorted(neighbours) for node, neighbours in adjacency.items()}


def _experiment_maps_root(maps_root: str | Path | None) -> Path:
    root = Path(maps_root) if maps_root else DEFAULT_MAPS_ROOT
    return root.parent if root.name.endswith("_naming") else root


def _ordered_prompt_parts(data: Mapping[str, object], order: str):
    node_ids = [node["ID"] for node in data["nodes"]]
    rewards = [node["ID"] for node in data["nodes"] if int(node.get("reward", 0)) == 1]
    adjacency = {node: [] for node in node_ids}
    for edge in data["links"]:
        source, target = edge["SOURCE"], edge["TARGET"]
        adjacency[source].append(target)
        adjacency[target].append(source)
    mapping = data.get("optimal_node_mapping") or {}
    optimal_path = data.get("optimal_path") or []
    successor = {left: right for left, right in zip(optimal_path[:-1], optimal_path[1:])}

    optimal_nodes = order.startswith("optimal_ordered_nodes")
    optimal_edges = order.endswith("optimal_ordered_edges")
    if optimal_nodes:
        node_order = sorted(node_ids, key=lambda node: mapping.get(str(node), 10**9))
        reward_order = sorted(rewards, key=lambda node: mapping.get(str(node), 10**9))
    else:
        node_order = sorted(node_ids)
        reward_order = sorted(rewards)

    ordered_adjacency = {}
    for node in node_ids:
        neighbours = list(adjacency[node])
        if optimal_edges:
            next_node = successor.get(node)
            first = [next_node] if next_node in neighbours else []
            remaining = [value for value in neighbours if value != next_node]
            remaining.sort(key=lambda value: mapping.get(str(value), 10**9))
            ordered_adjacency[node] = first + remaining
        else:
            ordered_adjacency[node] = sorted(neighbours)
    return node_order, reward_order, ordered_adjacency


def build_prompt_contexts(
    maps_root: str | Path | None = None,
    label_sets: Mapping[str, Sequence[str]] | None = None,
    max_maps: int | None = None,
    formats: Sequence[str] = ("adjacency", "incident"),
    orders: Sequence[str] = (
        "sorted_nodes_sorted_edges",
        "sorted_nodes_optimal_ordered_edges",
        "optimal_ordered_nodes_sorted_edges",
        "optimal_ordered_nodes_optimal_ordered_edges",
    ),
) -> pd.DataFrame:
    """Extract label-bearing graph-description lines actually used by ThinkAhead.

    The numeric condition uses ``original_naming``; people and places use their native map
    files. All four graph presentation orders and both graph-description formats are
    reconstructed exactly from the same ordering rules as ``GraphDescriber``.
    """
    label_sets = dict(label_sets or load_label_sets())
    root = _experiment_maps_root(maps_root)
    condition_for_set = {
        "numbers": "original_naming",
        "people": "names_naming",
        "places": "places_naming",
    }
    original_paths = sorted((root / "original_naming").glob("*.json"))
    if max_maps is not None:
        original_paths = original_paths[:max_maps]
    rows: list[dict[str, object]] = []

    for original_path in original_paths:
        trial_id = original_path.stem
        for set_name, labels_for_set in label_sets.items():
            condition = condition_for_set.get(set_name)
            if condition is None:
                # Exact prompt mode only includes conditions that were actually run. Use
                # counterfactual reasoning for colours/months/objects without new LLM calls.
                continue
            map_path = root / condition / original_path.name
            if map_path.exists():
                data = json.loads(map_path.read_text(encoding="utf-8"))
            else:
                original_data = json.loads(original_path.read_text(encoding="utf-8"))
                relabel = {int(node["ID"]): str(label_sets[set_name][int(node["ID"])]) for node in original_data["nodes"]}
                data = dict(original_data)
                data["start"] = relabel[int(original_data["start"])]
                data["nodes"] = [{**node, "ID": relabel[int(node["ID"])]} for node in original_data["nodes"]]
                data["links"] = [{**edge, "SOURCE": relabel[int(edge["SOURCE"])], "TARGET": relabel[int(edge["TARGET"])]} for edge in original_data["links"]]
                if original_data.get("optimal_path") is not None:
                    data["optimal_path"] = [relabel[int(node)] for node in original_data["optimal_path"]]
                if original_data.get("optimal_node_mapping") is not None:
                    data["optimal_node_mapping"] = {relabel[int(node)]: order_value for node, order_value in original_data["optimal_node_mapping"].items()}
            labels = [str(node["ID"]) for node in data["nodes"]]
            canonical = {str(node["ID"]): index for index, node in enumerate(data["nodes"])}
            start_label = str(data["start"])

            for order in orders:
                node_order, reward_order, adjacency = _ordered_prompt_parts(data, order)
                for format_name in formats:
                    lines: list[tuple[str, str, int | str]] = []
                    node_text = ", ".join(str(node) for node in node_order)
                    lines.append(("nodes_header", f"G describes a graph among nodes {node_text}.", "all"))
                    lines.append(("start", f"Start Node: {start_label}", canonical[start_label]))
                    reward_text = ", ".join(str(node) for node in reward_order)
                    lines.append(("rewards", f"Reward Nodes: {reward_text}", "rewards"))
                    if format_name == "adjacency":
                        for node in node_order:
                            neighbours = ", ".join(str(value) for value in adjacency[node])
                            lines.append(("adjacency", f"{node}: [{neighbours}]", canonical[str(node)]))
                    elif format_name == "incident":
                        for node in node_order:
                            neighbours = adjacency[node]
                            noun = "node" if len(neighbours) == 1 else "nodes"
                            lines.append((
                                "incident",
                                f"Node {node} is connected to {noun} {', '.join(str(value) for value in neighbours)}.",
                                canonical[str(node)],
                            ))
                    else:
                        raise ValueError(f"Unknown prompt format: {format_name}")

                    for line_index, (role, sentence, focal) in enumerate(lines):
                        mentioned = [label for label in labels if _contains(sentence, label)]
                        for label in mentioned:
                            rows.append(_make_row(
                                set_name=set_name,
                                item=label,
                                canonical_item=canonical[label],
                                sentence=sentence,
                                all_labels=labels,
                                source="experiment_prompt",
                                domain="experiment",
                                role=role,
                                trial_id=trial_id,
                                graph_naming=condition,
                                match_id=f"{trial_id}|{order}|{format_name}|{role}|{focal}|{canonical[label]}",
                                metadata={"prompt_format": format_name, "graph_description_order": order},
                            ))
    return pd.DataFrame(rows)

def build_synthetic_graph_contexts(
    maps_root: str | Path | None = None,
    label_sets: Mapping[str, Sequence[str]] | None = None,
    max_maps: int | None = None,
) -> pd.DataFrame:
    """Matched structural control; these sentences were not shown in the experiment."""
    label_sets = dict(label_sets or load_label_sets())
    rows: list[dict[str, object]] = []
    for trial_id, data in _load_original_maps(maps_root, max_maps):
        node_ids = sorted(int(node["ID"]) for node in data["nodes"])
        adjacency = _adjacency(data)
        start = int(data["start"])
        rewards = {int(node["ID"]) for node in data["nodes"] if int(node.get("reward", 0)) == 1}
        for set_name, labels in label_sets.items():
            if any(node >= len(labels) for node in node_ids):
                continue
            lookup = {node: str(labels[node]) for node in node_ids}
            present = [lookup[node] for node in node_ids]
            for node in node_ids:
                neighbours = [lookup[n] for n in adjacency[node]]
                if len(neighbours) == 1:
                    joined = neighbours[0]
                else:
                    joined = ", ".join(neighbours[:-1]) + ", and " + neighbours[-1]
                sentence = f"In the graph, {lookup[node]} is connected to {joined}."
                rows.append(_make_row(
                    set_name=set_name, item=lookup[node], canonical_item=node, sentence=sentence,
                    all_labels=present, source="synthetic_graph_control", domain="synthetic",
                    role="edge", trial_id=trial_id, graph_naming=f"synthetic_{set_name}",
                    match_id=f"{trial_id}|edge|{node}",
                ))
                if node == start:
                    rows.append(_make_row(
                        set_name=set_name, item=lookup[node], canonical_item=node,
                        sentence=f"The route starts at {lookup[node]}.", all_labels=present,
                        source="synthetic_graph_control", domain="synthetic", role="start",
                        trial_id=trial_id, graph_naming=f"synthetic_{set_name}",
                        match_id=f"{trial_id}|start|{node}",
                    ))
                if node in rewards:
                    rows.append(_make_row(
                        set_name=set_name, item=lookup[node], canonical_item=node,
                        sentence=f"{lookup[node]} is a reward node that must be visited.",
                        all_labels=present, source="synthetic_graph_control", domain="synthetic",
                        role="reward", trial_id=trial_id, graph_naming=f"synthetic_{set_name}",
                        match_id=f"{trial_id}|reward|{node}",
                    ))
    return pd.DataFrame(rows)


def _split_reasoning(text: str) -> list[str]:
    pieces: list[str] = []
    for line in str(text).splitlines() or [str(text)]:
        line = _LIST_PREFIX.sub("", line).strip()
        for piece in _SENTENCE_BOUNDARY.split(line):
            cleaned = _LIST_PREFIX.sub("", piece).strip()
            if cleaned and not re.fullmatch(r"\d+[.)]?", cleaned):
                pieces.append(cleaned)
    return pieces


def _context_token_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+|\d+", str(text)))


def _reasoning_style(text: str, mentioned_node_count: int = 0) -> str:
    """Coarse style label used to separate semantic prose from route notation."""
    value = str(text)
    arrows = len(re.findall(r"(?:->|→)", value))
    words = re.findall(r"[A-Za-z]+", value)
    prose_verbs = re.search(
        r"\b(?:is|are|was|were|be|starts?|moves?|visits?|connects?|connected|"
        r"choose|chosen|because|therefore|must|can|ensures?|allows?|returns?|goes?)\b",
        value,
        flags=re.IGNORECASE,
    )
    comma_segments = len([part for part in value.split(",") if part.strip()])
    if arrows >= 2:
        return "path"
    if mentioned_node_count >= 4 and comma_segments >= 4 and prose_verbs is None:
        return "path"
    if len(words) < 5:
        return "fragment"
    return "prose"


def _style_allowed(style: str, requested: str) -> bool:
    if requested == "all":
        return True
    return style == requested


_NAMING_TO_SET = {
    "names_naming": "people",
    "places_naming": "places",
    "colors_naming": "colors",
    "months_naming": "months",
    "objects_naming": "objects",
    "original_naming": "numbers",
    "random_naming": "numbers",
    "optimal_naming": "numbers",
}


def _infer_naming(path: Path) -> str | None:
    for part in path.parts:
        if part in _NAMING_TO_SET:
            return part
    return None


def _stable_id(*parts: object) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


def _mentioned_labels(
    sentence: str,
    labels: Sequence[str],
    set_name: str,
    numeric_policy: str,
) -> list[str]:
    """Find graph labels with one union-regex scan rather than one scan per label."""
    values = tuple(str(label) for label in labels)
    lookup = {label.casefold(): label for label in values}
    found: list[str] = []
    seen: set[str] = set()
    for match in _union_pattern(values).finditer(sentence):
        label = lookup.get(match.group(0).casefold())
        if label is None or label in seen:
            continue
        if set_name == "numbers" and numeric_policy == "strict" and not _numeric_explicit(sentence, label):
            continue
        seen.add(label)
        found.append(label)
    return found


def _replace_with_placeholders(
    sentence: str,
    label_to_canonical: Mapping[str, int],
    mentioned_labels: Sequence[str],
) -> str:
    if not mentioned_labels:
        return sentence
    lookup = {label.casefold(): int(label_to_canonical[label]) for label in mentioned_labels}
    pattern = _union_pattern(tuple(mentioned_labels))
    return pattern.sub(
        lambda match: f"[[NODE_{lookup[match.group(0).casefold()]}]]",
        sentence,
    )


def _render_placeholders(
    canonical_sentence: str,
    target_labels: Sequence[str],
    focal: int,
    mode: str,
) -> tuple[str, str, str]:
    placeholder = re.compile(r"\[\[NODE_(\d+)\]\]")

    def render(match: re.Match[str], target_mode: str) -> str:
        canonical = int(match.group(1))
        if target_mode == "masked_all":
            return "[NODE]"
        if canonical == focal and target_mode == "masked_target":
            return "[TARGET]"
        if mode == "focal-only" and canonical != focal:
            return "[OTHER_NODE]"
        if canonical >= len(target_labels):
            return "[OTHER_NODE]"
        return str(target_labels[canonical])

    sentence = placeholder.sub(lambda match: render(match, "sentence"), canonical_sentence)
    masked_target = placeholder.sub(lambda match: render(match, "masked_target"), canonical_sentence)
    masked_all = placeholder.sub(lambda match: render(match, "masked_all"), canonical_sentence)
    return sentence, masked_target, masked_all


def _numeric_explicit(sentence: str, label: str) -> bool:
    escaped = re.escape(label)
    patterns = [
        rf"\b(?:node|nodes|start|reward|path|move|visit|visited|go|from|to|edge|neighbor|neighbour)\s*(?:id\s*)?{escaped}(?!\w)",
        rf"(?<!\w){escaped}(?!\w)\s*(?:->|→|:|\]|\)|,)",
        rf"(?:->|→|\[|\(|,)\s*{escaped}(?!\w)",
    ]
    return any(re.search(pattern, sentence, flags=re.IGNORECASE) for pattern in patterns)


def extract_reasoning_contexts(
    results_root: str | Path | None = None,
    maps_root: str | Path | None = None,
    numeric_policy: str = "strict",
    max_files: int | None = None,
    min_context_tokens: int = 5,
    reasoning_style: str = "prose",
) -> pd.DataFrame:
    """Extract observed label mentions from saved model reasoning.

    Exact duplicates from timestamped copies of a results file are removed using a
    stable ID based on the run directory, trial, row, sentence, and text. The same ID
    is attached to every focal label from that sentence so classifiers can keep those
    rows in one fold.
    """
    results_root = Path(results_root) if results_root else DEFAULT_RESULTS_ROOT
    maps_root = Path(maps_root) if maps_root else DEFAULT_MAPS_ROOT
    result_paths = sorted(results_root.rglob("results*.csv"))
    if max_files is not None:
        result_paths = result_paths[:max_files]
    rows: list[dict[str, object]] = []
    seen_contexts: set[str] = set()

    for result_path in result_paths:
        naming = _infer_naming(result_path)
        if naming is None:
            continue
        set_name = _NAMING_TO_SET[naming]
        try:
            frame = pd.read_csv(result_path)
        except Exception:
            continue
        reasoning_column = next((c for c in ("reasoning", "cot", "response") if c in frame.columns), None)
        trial_column = next((c for c in ("trialID", "TrialID", "trial_id") if c in frame.columns), None)
        if reasoning_column is None or trial_column is None:
            continue

        for row_index, record in frame.iterrows():
            trial_id = str(record.get(trial_column, ""))
            map_path = maps_root / naming / f"{trial_id}.json"
            if not map_path.exists():
                continue
            try:
                data = json.loads(map_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            labels = [str(node["ID"]) for node in data["nodes"]]
            canonical = {str(node["ID"]): index for index, node in enumerate(data["nodes"])}
            reasoning = record.get(reasoning_column)
            if reasoning is None or (isinstance(reasoning, float) and pd.isna(reasoning)):
                continue
            for sentence_index, sentence in enumerate(_split_reasoning(str(reasoning))):
                if _context_token_count(sentence) < min_context_tokens:
                    continue
                context_id = _stable_id(
                    result_path.parent.resolve(), row_index, trial_id, sentence_index, sentence
                )
                if context_id in seen_contexts:
                    continue
                mentioned = _mentioned_labels(sentence, labels, set_name, numeric_policy)
                if not mentioned:
                    continue
                style = _reasoning_style(sentence, mentioned_node_count=len(mentioned))
                if not _style_allowed(style, reasoning_style):
                    continue
                seen_contexts.add(context_id)
                for label in mentioned:
                    rows.append(_make_row(
                        set_name=set_name,
                        item=label,
                        canonical_item=canonical[label],
                        sentence=sentence,
                        all_labels=labels,
                        source="experiment_reasoning",
                        domain="experiment",
                        role="reasoning",
                        trial_id=trial_id,
                        result_file=str(result_path.relative_to(PROJECT_ROOT)) if result_path.is_relative_to(PROJECT_ROOT) else str(result_path),
                        graph_naming=naming,
                        match_id=f"observed|{context_id}|{canonical[label]}",
                        context_id=context_id,
                        metadata={
                            "numeric_policy": numeric_policy,
                            "base_set": set_name,
                            "counterfactual": False,
                            "source_row": row_index,
                            "sentence_index": sentence_index,
                            "reasoning_style": style,
                        },
                    ))
    return pd.DataFrame(rows)


def extract_counterfactual_reasoning_contexts(
    results_root: str | Path | None = None,
    maps_root: str | Path | None = None,
    label_sets: Mapping[str, Sequence[str]] | None = None,
    base_sets: Sequence[str] = ("people", "numbers"),
    numeric_policy: str = "strict",
    mode: str = "focal-only",
    common_items_only: bool = True,
    max_files: int | None = None,
    min_context_tokens: int = 5,
    reasoning_style: str = "prose",
    candidate_cap_per_base_item: int | None = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Relabel saved reasoning into matched semantic counterfactuals.

    No model call is made. Existing reasoning is canonicalised to ``[[NODE_i]]`` and
    rendered once per requested semantic set. ``focal-only`` exposes only the focal
    label and masks every other graph node as ``[OTHER_NODE]``; this removes neighbour
    label leakage and lets the natural 12-month set participate without inventing
    synthetic month labels. ``all-labels`` relabels every recognised node mention and
    skips a target set when it lacks a required canonical item.

    A deterministic reservoir is kept per observed base set and canonical focal item
    before semantic expansion. This prevents millions of repeated rows when reusing all
    saved runs while retaining a representative sample for each item.
    """
    if mode not in {"focal-only", "all-labels"}:
        raise ValueError("counterfactual mode must be 'focal-only' or 'all-labels'.")
    label_sets = dict(label_sets or load_label_sets())
    base_sets = {str(value) for value in base_sets}
    known_sources = set(_NAMING_TO_SET.values())
    if not base_sets.issubset(known_sources):
        raise ValueError(f"Unknown counterfactual base sets: {sorted(base_sets - known_sources)}")
    common_limit = min(len(values) for values in label_sets.values()) if common_items_only else None

    results_root = Path(results_root) if results_root else DEFAULT_RESULTS_ROOT
    maps_root = Path(maps_root) if maps_root else DEFAULT_MAPS_ROOT
    result_paths = sorted(results_root.rglob("results*.csv"))
    if max_files is not None:
        result_paths = result_paths[:max_files]

    reservoirs: dict[tuple[str, int], list[dict[str, object]]] = {}
    seen_counts: dict[tuple[str, int], int] = {}
    rng = random.Random(seed)
    seen_contexts: set[str] = set()

    def keep_candidate(key: tuple[str, int], candidate: dict[str, object]) -> None:
        count = seen_counts.get(key, 0) + 1
        seen_counts[key] = count
        bucket = reservoirs.setdefault(key, [])
        if candidate_cap_per_base_item is None or len(bucket) < candidate_cap_per_base_item:
            bucket.append(candidate)
            return
        replacement = rng.randrange(count)
        if replacement < candidate_cap_per_base_item:
            bucket[replacement] = candidate

    for result_path in result_paths:
        naming = _infer_naming(result_path)
        if naming is None:
            continue
        base_set = _NAMING_TO_SET[naming]
        if base_set not in base_sets:
            continue
        try:
            frame = pd.read_csv(result_path)
        except Exception:
            continue
        reasoning_column = next((c for c in ("reasoning", "cot", "response") if c in frame.columns), None)
        trial_column = next((c for c in ("trialID", "TrialID", "trial_id") if c in frame.columns), None)
        if reasoning_column is None or trial_column is None:
            continue

        for row_index, record in frame.iterrows():
            trial_id = str(record.get(trial_column, ""))
            map_path = maps_root / naming / f"{trial_id}.json"
            if not map_path.exists():
                continue
            try:
                data = json.loads(map_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            source_labels = [str(node["ID"]) for node in data["nodes"]]
            canonical = {str(node["ID"]): index for index, node in enumerate(data["nodes"])}
            reasoning = record.get(reasoning_column)
            if reasoning is None or (isinstance(reasoning, float) and pd.isna(reasoning)):
                continue

            for sentence_index, base_sentence in enumerate(_split_reasoning(str(reasoning))):
                if _context_token_count(base_sentence) < min_context_tokens:
                    continue
                base_context_id = _stable_id(
                    result_path.parent.resolve(), row_index, trial_id, sentence_index, base_sentence
                )
                if base_context_id in seen_contexts:
                    continue
                focal_labels = _mentioned_labels(
                    base_sentence, source_labels, base_set, numeric_policy
                )
                if not focal_labels:
                    continue
                # Once a numeric sentence is known to contain an explicit graph-node
                # mention, mask every map-number token in it. This prevents neighbours
                # such as "or 11" from leaking the numerical base condition while still
                # using strict mentions to decide which items become focal examples.
                mask_labels = (
                    _mentioned_labels(base_sentence, source_labels, base_set, "loose")
                    if base_set == "numbers"
                    else focal_labels
                )
                style = _reasoning_style(
                    base_sentence, mentioned_node_count=len(mask_labels)
                )
                if not _style_allowed(style, reasoning_style):
                    continue
                mentioned_canonical = sorted({canonical[label] for label in mask_labels})
                focal_canonical = sorted({canonical[label] for label in focal_labels})
                mentioned_focals = (
                    [value for value in focal_canonical if value < common_limit]
                    if common_limit is not None
                    else focal_canonical
                )
                if not mentioned_focals:
                    continue
                canonical_sentence = _replace_with_placeholders(
                    base_sentence, canonical, mask_labels
                )
                seen_contexts.add(base_context_id)
                result_file = (
                    str(result_path.relative_to(PROJECT_ROOT))
                    if result_path.is_relative_to(PROJECT_ROOT)
                    else str(result_path)
                )
                for focal in mentioned_focals:
                    keep_candidate(
                        (base_set, focal),
                        {
                            "base_set": base_set,
                            "naming": naming,
                            "trial_id": trial_id,
                            "result_file": result_file,
                            "base_context_id": base_context_id,
                            "canonical_sentence": canonical_sentence,
                            "row_index": row_index,
                            "sentence_index": sentence_index,
                            "mentioned_canonical": mentioned_canonical,
                            "style": style,
                            "focal": focal,
                        },
                    )

    rows: list[dict[str, object]] = []
    for (base_set, focal), candidates in sorted(reservoirs.items()):
        for candidate in candidates:
            mentioned_canonical = candidate["mentioned_canonical"]
            for target_set, target_labels in label_sets.items():
                if focal >= len(target_labels):
                    continue
                if mode == "all-labels" and any(
                    value >= len(target_labels) for value in mentioned_canonical
                ):
                    continue
                sentence, masked_target, masked_all = _render_placeholders(
                    str(candidate["canonical_sentence"]), target_labels, focal, mode
                )
                item = str(target_labels[focal])
                base_context_id = str(candidate["base_context_id"])
                row = _make_row(
                    set_name=target_set,
                    item=item,
                    canonical_item=focal,
                    sentence=sentence,
                    all_labels=[str(value) for value in target_labels],
                    source="counterfactual_reasoning",
                    domain="counterfactual_experiment",
                    role="reasoning",
                    trial_id=str(candidate["trial_id"]),
                    result_file=str(candidate["result_file"]),
                    graph_naming=f"counterfactual_{target_set}",
                    match_id=f"counterfactual|{base_context_id}|{focal}",
                    context_id=base_context_id,
                    metadata={
                        "base_set": base_set,
                        "base_graph_naming": candidate["naming"],
                        "counterfactual": target_set != base_set,
                        "observed_surface": target_set == base_set,
                        "counterfactual_mode": mode,
                        "canonical_sentence": candidate["canonical_sentence"],
                        "source_row": candidate["row_index"],
                        "sentence_index": candidate["sentence_index"],
                        "mentioned_node_count": len(mentioned_canonical),
                        "reasoning_style": candidate["style"],
                    },
                )
                row["masked_target"] = masked_target
                row["masked_all"] = masked_all
                rows.append(row)
    return pd.DataFrame(rows)

def _iter_corpus_texts(path: Path, text_column: str | None = None) -> Iterator[str]:
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(
            f"Generic corpus not found: {path}. Check the path with `ls -lh` before running."
        )
    supported = {".txt", ".md", ".csv", ".jsonl", ".ndjson"}
    if path.is_file() and path.suffix.lower() not in supported:
        raise ValueError(
            f"Unsupported generic corpus file type: {path.suffix or '<none>'}. "
            "Expected txt, md, csv, jsonl, or ndjson."
        )
    paths = (
        [candidate for candidate in sorted(path.rglob("*")) if candidate.is_file() and candidate.suffix.lower() in supported]
        if path.is_dir()
        else [path]
    )
    if not paths:
        raise ValueError(
            f"No supported corpus files found under {path}; expected txt, md, csv, jsonl, or ndjson."
        )
    for current in paths:
        if not current.is_file():
            continue
        suffix = current.suffix.lower()
        if suffix in {".txt", ".md"}:
            yield current.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".csv":
            frame = pd.read_csv(current)
            column = text_column or next((c for c in ("text", "content", "sentence", "body") if c in frame.columns), None)
            if column is None:
                raise ValueError(f"No text column found in {current}; pass --generic-text-column.")
            for value in frame[column].dropna().astype(str):
                yield value
        elif suffix in {".jsonl", ".ndjson"}:
            with current.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, str):
                        yield obj
                    elif isinstance(obj, dict):
                        column = text_column or next((c for c in ("text", "content", "sentence", "body") if c in obj), None)
                        if column and obj.get(column) is not None:
                            yield str(obj[column])


def extract_generic_contexts(
    corpus_path: str | Path,
    label_sets: Mapping[str, Sequence[str]] | None = None,
    text_column: str | None = None,
    max_contexts_per_item: int | None = 200,
) -> pd.DataFrame:
    label_sets = dict(label_sets or load_label_sets())
    rows: list[dict[str, object]] = []
    counts: dict[tuple[str, str], int] = {}
    sentence_id = 0
    for document in _iter_corpus_texts(Path(corpus_path), text_column=text_column):
        for sentence in _split_reasoning(document):
            if len(sentence.split()) < 3:
                continue
            sentence_id += 1
            for set_name, labels in label_sets.items():
                mentioned = [str(label) for label in labels if _contains(sentence, str(label))]
                for label in mentioned:
                    key = (set_name, label)
                    if max_contexts_per_item is not None and counts.get(key, 0) >= max_contexts_per_item:
                        continue
                    counts[key] = counts.get(key, 0) + 1
                    rows.append(_make_row(
                        set_name=set_name,
                        item=label,
                        canonical_item=list(labels).index(label),
                        sentence=sentence,
                        all_labels=[str(x) for x in labels],
                        source="generic_corpus",
                        domain="generic",
                        role="generic",
                        match_id=f"generic|{sentence_id}|{set_name}|{label}",
                        context_id=f"generic|{sentence_id}",
                    ))
    return pd.DataFrame(rows)


def balance_contexts(
    frame: pd.DataFrame,
    max_contexts_per_item: int | None,
    min_contexts_per_item: int,
    seed: int,
    by_domain: bool = True,
) -> pd.DataFrame:
    if frame.empty:
        return frame

    rng_seed = seed
    selected_parts: list[pd.DataFrame] = []
    matched_mask = (
        frame.get("match_id", pd.Series("", index=frame.index)).fillna("").astype(str).str.len().gt(0)
        & frame.get("source", pd.Series("", index=frame.index)).isin(
            ["experiment_prompt", "synthetic_graph_control", "counterfactual_reasoning"]
        )
    )
    matched = frame[matched_mask].copy()
    unmatched = frame[~matched_mask].copy()

    # Sample matched relabellings by match_id so people/place/number triplets stay intact.
    if not matched.empty:
        group_columns = ["domain", "source", "canonical_item"] if by_domain else ["source", "canonical_item"]
        if "base_set" in matched and matched["base_set"].fillna("").astype(str).str.len().gt(0).any():
            group_columns.append("base_set")
        for _, group in matched.groupby(group_columns, dropna=False, sort=False):
            required_sets = set(group["set"].astype(str).unique())
            valid_ids = []
            for match_id, match_group in group.groupby("match_id", sort=False):
                if set(match_group["set"].astype(str)) == required_sets:
                    valid_ids.append(match_id)
            if len(valid_ids) < min_contexts_per_item:
                continue
            if max_contexts_per_item is not None and len(valid_ids) > max_contexts_per_item:
                valid_ids = (
                    pd.Series(valid_ids)
                    .sample(max_contexts_per_item, random_state=rng_seed)
                    .tolist()
                )
            selected_parts.append(group[group["match_id"].isin(valid_ids)])

    if not unmatched.empty:
        grouping = ["domain", "set", "item"] if by_domain and "domain" in unmatched else ["set", "item"]
        for _, group in unmatched.groupby(grouping, dropna=False, sort=False):
            if len(group) < min_contexts_per_item:
                continue
            if max_contexts_per_item is not None and len(group) > max_contexts_per_item:
                group = group.sample(max_contexts_per_item, random_state=rng_seed)
            selected_parts.append(group)

    if not selected_parts:
        return frame.iloc[0:0].copy()
    return pd.concat(selected_parts, ignore_index=True).reset_index(drop=True)

