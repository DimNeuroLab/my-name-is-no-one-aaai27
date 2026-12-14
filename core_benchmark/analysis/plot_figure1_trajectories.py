"""Generate the qualitative task/trajectory panel used as Figure 1.

The figure uses stored GPT-4.1 outputs only; it does not call a model API.
All three trajectory panels use task-description ID 1 and the same underlying
5x5, depth-3 graph.  Paths are displayed in common grid coordinates so that
the numeric and names encodings can be compared directly.
"""

from __future__ import annotations

import ast
import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from paper_style import (
    apply_style_from_config,
    figsize_fixed_width,
    load_paper_config,
)


ROOT = Path(__file__).resolve().parents[1]
TRIAL_ID = (
    "X5Y51001111101101111111111110111100100111111"
    "S20R5_6_12_14_16_23_"
)
TASK_DESCRIPTION_ID = 1
OUTPUT_PATH = ROOT.parent / "_reproduced_figures" / "figure1_trajectories.pdf"


@dataclass(frozen=True)
class Condition:
    panel: str
    title: str
    subtitle: str
    analysis_path: Path
    map_naming: str


CONDITIONS = (
    Condition(
        panel="b",
        title="GPT-4.1 Predict",
        subtitle="Numeric",
        analysis_path=ROOT
        / "results"
        / "gpt-4.1-2025-04-14"
        / "PredictStrategy"
        / "random_naming"
        / "sorted_nodes_sorted_edges"
        / "ids"
        / str(TASK_DESCRIPTION_ID)
        / "path_analysis_results.csv",
        map_naming="random_naming",
    ),
    Condition(
        panel="c",
        title="GPT-4.1 CoT",
        subtitle="Numeric",
        analysis_path=ROOT
        / "results"
        / "gpt-4.1-2025-04-14"
        / "CoTStrategy"
        / "random_naming"
        / "sorted_nodes_sorted_edges"
        / "ids"
        / str(TASK_DESCRIPTION_ID)
        / "path_analysis_results.csv",
        map_naming="random_naming",
    ),
    Condition(
        panel="d",
        title="GPT-4.1 CoT",
        subtitle="Names",
        analysis_path=ROOT
        / "results"
        / "gpt-4.1-2025-04-14"
        / "CoTStrategy"
        / "names_naming"
        / "sorted_nodes_sorted_edges"
        / "ids"
        / str(TASK_DESCRIPTION_ID)
        / "path_analysis_results.csv",
        # Names outputs are canonicalized back to original node IDs by the
        # stored analysis pipeline.
        map_naming="original_naming",
    ),
)


START_COLOR = "#2DBE6C"
REWARD_COLOR = "#8FD8FF"
NODE_COLOR = "#171717"
EDGE_COLOR = "#9AA1AA"
PATH_COLOR = "#3478F6"
STOP_COLOR = "#B42318"


def load_map(naming: str, trial_id: str = TRIAL_ID) -> dict[str, Any]:
    path = (
        ROOT
        / "experiment"
        / "task"
        / "thinkahead_maps"
        / "exp_maps"
        / naming
        / f"{trial_id}.json"
    )
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_trial_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["TrialID"]: row for row in csv.DictReader(handle)}


def load_trial_row(path: Path, trial_id: str = TRIAL_ID) -> dict[str, str]:
    rows = load_trial_rows(path)
    if trial_id not in rows:
        raise ValueError(f"Trial {trial_id} was not found in {path}")
    return rows[trial_id]


def node_positions(map_data: dict[str, Any]) -> dict[Any, tuple[int, int]]:
    return {node["ID"]: (node["X"], node["Y"]) for node in map_data["nodes"]}


def path_coordinates(
    row: dict[str, str], map_data: dict[str, Any]
) -> list[tuple[int, int]]:
    positions = node_positions(map_data)
    path = ast.literal_eval(row["valid_path_segment"])
    return [positions[node] for node in path]


def path_edges(path: list[tuple[int, int]]) -> set[
    tuple[tuple[int, int], tuple[int, int]]
]:
    return {
        tuple(sorted((source, target))) for source, target in zip(path, path[1:])
    }


def edge_jaccard(
    first: set[tuple[tuple[int, int], tuple[int, int]]],
    second: set[tuple[tuple[int, int], tuple[int, int]]],
) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def select_illustrative_trial() -> str:
    """Apply the selection rule reported in the Figure 1 caption."""

    rows_by_condition = {
        condition.panel: load_trial_rows(condition.analysis_path)
        for condition in CONDITIONS
    }
    shared_trials = set.intersection(
        *(set(rows) for rows in rows_by_condition.values())
    )
    candidates: list[tuple[float, str]] = []

    for trial_id in shared_trials:
        predict = rows_by_condition["b"][trial_id]
        cot_numeric = rows_by_condition["c"][trial_id]
        cot_names = rows_by_condition["d"][trial_id]
        if predict["grid_size"] != "X5Y5" or predict["depth_id"] != "3":
            continue

        predict_complete = (
            predict["task_completed_successfully"].strip().lower() == "true"
        )
        numeric_complete = (
            cot_numeric["task_completed_successfully"].strip().lower() == "true"
        )
        names_complete = (
            cot_names["task_completed_successfully"].strip().lower() == "true"
        )
        if predict_complete or not numeric_complete or names_complete:
            continue

        coordinate_paths = []
        for condition in CONDITIONS:
            row = rows_by_condition[condition.panel][trial_id]
            map_data = load_map(condition.map_naming, trial_id)
            coordinate_paths.append(path_coordinates(row, map_data))
        edge_sets = [path_edges(path) for path in coordinate_paths]
        overlaps = [
            edge_jaccard(first, second)
            for first, second in itertools.combinations(edge_sets, 2)
        ]
        candidates.append((sum(overlaps) / len(overlaps), trial_id))

    if not candidates:
        raise ValueError("No trial satisfies the Figure 1 selection rule")
    return min(candidates)[1]


def base_graph_geometry() -> tuple[
    list[tuple[tuple[int, int], tuple[int, int]]],
    list[tuple[int, int]],
    tuple[int, int],
    set[tuple[int, int]],
]:
    map_data = load_map("original_naming")
    positions = node_positions(map_data)
    edges = [
        (positions[edge["SOURCE"]], positions[edge["TARGET"]])
        for edge in map_data["links"]
    ]
    nodes = list(positions.values())
    start = positions[map_data["start"]]
    rewards = {
        positions[node["ID"]] for node in map_data["nodes"] if node["reward"] == 1
    }
    return edges, nodes, start, rewards


def draw_base_graph(
    ax: plt.Axes,
    edges: list[tuple[tuple[int, int], tuple[int, int]]],
    nodes: list[tuple[int, int]],
    start: tuple[int, int],
    rewards: set[tuple[int, int]],
) -> None:
    for source, target in edges:
        ax.plot(
            [source[0], target[0]],
            [source[1], target[1]],
            color=EDGE_COLOR,
            linewidth=0.65,
            zorder=1,
        )

    ordinary = [node for node in nodes if node != start and node not in rewards]
    if ordinary:
        x, y = zip(*ordinary)
        ax.scatter(x, y, s=13, c=NODE_COLOR, linewidths=0, zorder=4)

    reward_nodes = sorted(rewards - {start})
    if reward_nodes:
        x, y = zip(*reward_nodes)
        ax.scatter(
            x,
            y,
            s=31,
            c=REWARD_COLOR,
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
        )

    ax.scatter(
        [start[0]],
        [start[1]],
        s=35,
        c=START_COLOR,
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
    )

    ax.set_xlim(-0.28, 4.28)
    ax.set_ylim(-0.28, 4.28)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw_path(ax: plt.Axes, path: list[tuple[int, int]], complete: bool) -> None:
    for index, (source, target) in enumerate(zip(path, path[1:])):
        arrow = FancyArrowPatch(
            source,
            target,
            arrowstyle="-|>",
            mutation_scale=5.7,
            color=PATH_COLOR,
            linewidth=1.8,
            shrinkA=2.8,
            shrinkB=3.2,
            alpha=0.94,
            zorder=3,
        )
        ax.add_patch(arrow)

    if not complete and path:
        endpoint = path[-1]
        ax.scatter(
            [endpoint[0]],
            [endpoint[1]],
            marker="x",
            s=38,
            c=STOP_COLOR,
            linewidths=1.35,
            zorder=8,
        )


def make_figure() -> None:
    config = load_paper_config()
    apply_style_from_config(config)
    selected_trial = select_illustrative_trial()
    if selected_trial != TRIAL_ID:
        raise ValueError(
            f"Selection rule returned {selected_trial}, expected {TRIAL_ID}"
        )

    figure, axes = plt.subplots(
        1,
        4,
        figsize=figsize_fixed_width(
            config, width_key="textwidth", height_in=2.30
        ),
    )
    edges, nodes, start, rewards = base_graph_geometry()

    draw_base_graph(axes[0], edges, nodes, start, rewards)
    axes[0].set_title(
        "(a) Problem graph\n ",
        fontsize=9.1,
        pad=3,
        linespacing=1.05,
    )
    axes[0].text(
        0.5,
        -0.08,
        "Collect all 5 rewards",
        transform=axes[0].transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
    )

    for ax, condition in zip(axes[1:], CONDITIONS):
        row = load_trial_row(condition.analysis_path)
        map_data = load_map(condition.map_naming)
        coordinates = path_coordinates(row, map_data)
        complete = row["task_completed_successfully"].strip().lower() == "true"
        rewards_collected = round(
            float(row["percentage_total_rewards_collected_in_valid_segment"])
            * len(rewards)
            / 100
        )

        draw_base_graph(ax, edges, nodes, start, rewards)
        draw_path(ax, coordinates, complete)
        ax.set_title(
            f"({condition.panel}) {condition.title}\n{condition.subtitle}",
            fontsize=9.1,
            pad=3,
            linespacing=1.05,
        )
        status = "complete" if complete else "incomplete"
        ax.text(
            0.5,
            -0.08,
            f"{rewards_collected}/5 rewards ({status})",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.6,
        )

    numeric_excerpt = "\n".join(
        [
            "Start Node: 8",
            "Reward Nodes: 6, 12, 15, 16, 19",
            "Node 8 is connected to nodes 5, 20.",
            "Node 12 is connected to nodes 0, 22.",
            "Node 15 is connected to nodes 4, 7.",
            "Node 16 is connected to nodes 13, 18, 24.",
            "Node 19 is connected to nodes 20, 23.",
            "Node 6 is connected to nodes 2, 22, 23, 24.",
        ]
    )
    names_excerpt = "\n".join(
        [
            "Start Node: Gianna",
            "Reward Nodes: David, Elijah, Henry, Owen, Riley",
            "Node Gianna is connected to nodes Alexander, Liam.",
            "Node Henry is connected to nodes Emily, Mia.",
            "Node Owen is connected to nodes James, Nora.",
            "Node Elijah is connected to nodes Hazel, Joseph, Madison.",
            "Node David is connected to nodes Alexander, Harper.",
            "Node Riley is connected to nodes Harper, Madison, Mia, Michael.",
        ]
    )
    for x in (0.012, 0.512):
        figure.add_artist(
            Rectangle(
                (x, 0.012),
                0.476,
                0.285,
                transform=figure.transFigure,
                clip_on=False,
                facecolor="#F7F7F7",
                edgecolor="#8E949B",
                linewidth=0.7,
            )
        )
    figure.text(
        0.25,
        0.345,
        "(e) Numeric input excerpt",
        ha="center",
        va="center",
        fontsize=9.1,
        fontfamily="serif",
    )
    figure.text(
        0.75,
        0.345,
        "(f) Names input excerpt",
        ha="center",
        va="center",
        fontsize=9.1,
        fontfamily="serif",
    )
    figure.text(
        0.025,
        0.277,
        numeric_excerpt,
        ha="left",
        va="top",
        fontsize=5.4,
        fontfamily="monospace",
        linespacing=1.13,
    )
    figure.text(
        0.525,
        0.277,
        names_excerpt,
        ha="left",
        va="top",
        fontsize=5.4,
        fontfamily="monospace",
        linespacing=1.13,
    )
    figure.subplots_adjust(
        left=0.012,
        right=0.995,
        top=0.94,
        bottom=0.47,
        wspace=0.17,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


if __name__ == "__main__":
    make_figure()
