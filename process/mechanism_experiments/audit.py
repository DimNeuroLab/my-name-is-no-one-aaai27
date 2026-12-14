"""Independent integrity audit for the mechanism-analysis inputs.

This deliberately does not use the repository's Analyzer class. It reparses
each emitted path and checks it directly against the corresponding map JSON.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = Path(__file__).resolve().parent / "results"


def map_constraints(trial_id: str, naming: str) -> tuple[str, set[str], set[tuple[str, str]]]:
    path = (
        ROOT
        / "experiment"
        / "task"
        / "thinkahead_maps"
        / "exp_maps"
        / naming
        / f"{trial_id}.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    rewards = {str(node) for node in data["reward_node_ids"]}
    edges: set[tuple[str, str]] = set()
    for edge in data["links"]:
        source, target = str(edge["SOURCE"]), str(edge["TARGET"])
        edges.update(((source, target), (target, source)))
    return str(data["start"]), rewards, edges


def independently_score(
    path_value: object,
    start: str,
    rewards: set[str],
    edges: set[tuple[str, str]],
) -> tuple[float, float, bool]:
    if not isinstance(path_value, str):
        return 0.0, 0.0, True
    try:
        path = [str(node) for node in ast.literal_eval(path_value)]
    except (SyntaxError, ValueError):
        return 0.0, 0.0, True

    valid: list[str] = []
    visited: set[str] = set()
    if path and path[0] == start:
        valid = [path[0]]
        visited = {path[0]}
        for node in path[1:]:
            if node in visited or (valid[-1], node) not in edges:
                break
            valid.append(node)
            visited.add(node)

    reward = len(rewards.intersection(valid)) / len(rewards)
    success = float(rewards.issubset(visited))
    return reward, success, False


def audit_llm_runs() -> dict[str, int]:
    runs = pd.read_csv(RESULTS / "llm_run_outcomes.csv")
    cache: dict[tuple[str, str], tuple[str, set[str], set[tuple[str, str]]]] = {}
    reward_mismatches = 0
    success_mismatches = 0
    malformed_or_no_path = 0

    for _, run in runs.iterrows():
        key = (run["trial_id"], run["naming"])
        constraints = cache.setdefault(key, map_constraints(*key))
        reward, success, malformed = independently_score(
            run["path"], *constraints
        )
        malformed_or_no_path += int(malformed)
        reward_mismatches += int(abs(reward - float(run["reward"])) > 1e-9)
        success_mismatches += int(success != float(run["success"]))

    return {
        "runs": len(runs),
        "condition_specific_maps": len(cache),
        "malformed_or_no_path": malformed_or_no_path,
        "reward_mismatches": reward_mismatches,
        "success_mismatches": success_mismatches,
    }


def audit_astar_paths() -> dict[str, int]:
    paths = pd.read_csv(
        ROOT / "results" / "search_algorithms" / "astar_farthest" / "results.csv"
    )
    invalid = 0
    for _, record in paths.iterrows():
        map_path = (
            ROOT
            / "experiment"
            / "task"
            / "thinkahead_maps"
            / "exp_maps"
            / "original_naming"
            / f"{record['trialID']}.json"
        )
        data = json.loads(map_path.read_text(encoding="utf-8"))
        path = [int(node) for node in ast.literal_eval(record["path"])]
        edges: set[tuple[int, int]] = set()
        for edge in data["links"]:
            source, target = int(edge["SOURCE"]), int(edge["TARGET"])
            edges.update(((source, target), (target, source)))
        rewards = {int(node) for node in data["reward_node_ids"]}
        valid = (
            path[0] == int(data["start"])
            and len(path) == len(set(path))
            and all(edge in edges for edge in zip(path, path[1:]))
            and rewards.issubset(path)
        )
        invalid += int(not valid)
    return {
        "paths": len(paths),
        "valid_solutions": len(paths) - invalid,
        "invalid_solutions": invalid,
    }


def audit_neutral_serialization() -> pd.DataFrame:
    """Measure order changes induced by sorting after relabeling."""

    trials = (
        ROOT
        / "experiment"
        / "task"
        / "thinkahead_maps"
        / "maps_main_exp.txt"
    ).read_text(encoding="utf-8").split()
    maps_root = (
        ROOT / "experiment" / "task" / "thinkahead_maps" / "exp_maps"
    )
    rows: list[dict] = []
    for trial_id in trials:
        node_orders: dict[str, list[tuple[int, int]]] = {}
        neighbor_orders: dict[
            str, dict[tuple[int, int], list[tuple[int, int]]]
        ] = {}
        for naming in ("random_naming", "names_naming"):
            data = json.loads(
                (maps_root / naming / f"{trial_id}.json").read_text(
                    encoding="utf-8"
                )
            )
            coordinates = {
                str(node["ID"]): (int(node["X"]), int(node["Y"]))
                for node in data["nodes"]
            }
            labels = [node["ID"] for node in data["nodes"]]
            node_orders[naming] = [
                coordinates[str(label)] for label in sorted(labels)
            ]
            adjacency = {str(label): [] for label in labels}
            for edge in data["links"]:
                source, target = str(edge["SOURCE"]), str(edge["TARGET"])
                adjacency[source].append(target)
                adjacency[target].append(source)
            neighbor_orders[naming] = {
                coordinates[label]: [
                    coordinates[neighbor] for neighbor in sorted(neighbors)
                ]
                for label, neighbors in adjacency.items()
            }

        numeric = node_orders["random_naming"]
        names = node_orders["names_naming"]
        numeric_rank = {node: rank for rank, node in enumerate(numeric)}
        names_rank = {node: rank for rank, node in enumerate(names)}
        canonical_nodes = sorted(numeric_rank)
        row_tau = kendalltau(
            [numeric_rank[node] for node in canonical_nodes],
            [names_rank[node] for node in canonical_nodes],
        ).statistic
        same_neighbors = [
            neighbor_orders["random_naming"][node]
            == neighbor_orders["names_naming"][node]
            for node in canonical_nodes
            if len(neighbor_orders["random_naming"][node]) > 1
        ]
        rows.append(
            {
                "trial_id": trial_id,
                "n_nodes": len(canonical_nodes),
                "row_kendall_tau": row_tau,
                "same_row_position_fraction": np.mean(
                    [left == right for left, right in zip(numeric, names)]
                ),
                "mean_normalized_row_displacement": np.mean(
                    [
                        abs(numeric_rank[node] - names_rank[node])
                        / (len(canonical_nodes) - 1)
                        for node in canonical_nodes
                    ]
                ),
                "same_neighbor_order_fraction": np.mean(same_neighbors),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "neutral_serialization_audit.csv", index=False)
    return frame


def main() -> None:
    llm = audit_llm_runs()
    astar = audit_astar_paths()
    serialization = audit_neutral_serialization()
    intended_runs = 1_800
    unrecorded_runs = intended_runs - llm["runs"]
    passed = (
        llm["reward_mismatches"] == 0
        and llm["success_mismatches"] == 0
        and astar["invalid_solutions"] == 0
    )
    report = f"""# Independent input audit

Overall status: **{"PASS" if passed else "FAIL"}**

## Stored GPT-4.1 CoT runs

- Intended attempts: {intended_runs:,}
- Runs independently reparsed: {llm["runs"]:,}
- Attempts absent from stored files: {unrecorded_runs:,}
- Condition-specific maps checked: {llm["condition_specific_maps"]:,}
- Explicit malformed/no-path rows: {llm["malformed_or_no_path"]:,}
- Reward mismatches against stored analysis: {llm["reward_mismatches"]:,}
- Success mismatches against stored analysis: {llm["success_mismatches"]:,}

The absent attempts comprise 12 numeric and two names attempts. They cannot be
classified from the stored result rows.

## Fixed-search inputs

- A* paths independently checked: {astar["paths"]:,}
- Valid, non-revisiting solutions collecting every reward: {astar["valid_solutions"]:,}
- Invalid solutions: {astar["invalid_solutions"]:,}

## Neutral-label serialization audit

The current `sorted_nodes_sorted_edges` formatter sorts the relabeled values.
It therefore gives numeric and names conditions different canonical row and
neighbor orders.

- Mean Kendall correlation between numeric and names row order:
  {serialization["row_kendall_tau"].mean():.3f}
- Mean fraction of nodes retaining the same row position:
  {serialization["same_row_position_fraction"].mean():.3f}
- Mean normalized row displacement:
  {serialization["mean_normalized_row_displacement"].mean():.3f}
- Mean fraction of degree>1 nodes retaining identical neighbor order:
  {serialization["same_neighbor_order_fraction"].mean():.3f}

Per-graph values are saved in `neutral_serialization_audit.csv`.

The audit uses a separate lightweight path evaluator rather than the
repository's existing Analyzer implementation.
"""
    output = RESULTS / "audit_report.md"
    output.write_text(report, encoding="utf-8")
    print(report)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
