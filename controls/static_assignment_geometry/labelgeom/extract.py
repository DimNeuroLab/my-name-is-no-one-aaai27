"""Recover graph structure, label sets and role assignments from the archive.

Everything here is read out of ``results/call_manifest.jsonl``, which stores the
full chat messages for every call, including the rendered ``graph_definition``.
That means the label-to-node assignment the model actually saw is recoverable
without the upstream experiment package.

No model is called and no file is written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import pandas as pd

NODES_RE = re.compile(r"G describes a graph among nodes (?P<labels>.+?)\.\s*\n", re.S)
START_RE = re.compile(r"^Start Node:\s*(?P<start>.+?)\s*$", re.M)
REWARD_RE = re.compile(r"^Reward Nodes:\s*(?P<rewards>.+?)\s*$", re.M)
# The archive renders edges two ways, selected by task_desc_id parity:
#   adjacency: "Harper: [Grace, Henry, Riley]"
#   incident:  "Node Harper is connected to nodes Grace, Henry, Riley."
# Both must parse, otherwise every adjacency-derived feature silently becomes
# NaN on half the design and the analysis quietly loses 18 of 36 graphs.
ADJACENCY_EDGE_RE = re.compile(
    r"^(?P<node>[^:\n\[\]]+):\s*\[(?P<neighbours>.*?)\]\s*$", re.M
)
INCIDENT_EDGE_RE = re.compile(
    r"^Node\s+(?P<node>.+?)\s+is\s+connected\s+to\s+nodes?\s+(?P<neighbours>.+?)\s*\.\s*$",
    re.M,
)


@dataclass(frozen=True)
class GraphView:
    """One graph exactly as one representation rendered it to the model."""

    trial_id: str
    task_id: int
    naming: str
    labels: tuple[str, ...]
    start: str
    rewards: frozenset[str]
    adjacency: dict[str, tuple[str, ...]] = field(compare=False)

    @property
    def n_nodes(self) -> int:
        return len(self.labels)

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        seen: set[tuple[str, str]] = set()
        for node, neighbours in self.adjacency.items():
            for other in neighbours:
                seen.add((node, other) if node < other else (other, node))
        return tuple(sorted(seen))

    def degree(self, label: str) -> int:
        return len(self.adjacency.get(label, ()))


def parse_graph_definition(user_message: str) -> tuple[
    tuple[str, ...], str, frozenset[str], dict[str, tuple[str, ...]]
]:
    """Parse the rendered ``graph_definition`` block of a user turn."""

    nodes_match = NODES_RE.search(user_message)
    start_match = START_RE.search(user_message)
    reward_match = REWARD_RE.search(user_message)
    if not (nodes_match and start_match and reward_match):
        raise ValueError("user turn does not contain a parseable graph definition")

    labels = tuple(part.strip() for part in nodes_match.group("labels").split(","))
    start = start_match.group("start").strip()
    rewards = frozenset(
        part.strip() for part in reward_match.group("rewards").split(",") if part.strip()
    )

    label_set = set(labels)
    adjacency: dict[str, set[str]] = {label: set() for label in labels}
    matched = 0
    for pattern in (ADJACENCY_EDGE_RE, INCIDENT_EDGE_RE):
        for match in pattern.finditer(user_message):
            node = match.group("node").strip()
            if node not in label_set:
                # Skips "Start Node:"/"Reward Nodes:" and any prose that
                # happens to look like an edge line.
                continue
            neighbours = {
                part.strip()
                for part in match.group("neighbours").split(",")
                if part.strip() in label_set
            }
            if not neighbours:
                continue
            matched += 1
            adjacency[node] |= neighbours
            # Force symmetry: the incident rendering lists each edge from both
            # endpoints, the adjacency rendering does too, but neither is
            # guaranteed, and the geometry features assume an undirected graph.
            for other in neighbours:
                adjacency[other].add(node)

    if matched == 0:
        raise ValueError(
            "no edge lines parsed; the graph serialization is not recognised"
        )

    if start not in label_set:
        raise ValueError(f"start node {start!r} not among graph labels")
    if not rewards <= label_set:
        raise ValueError("reward nodes not a subset of graph labels")

    isolated = [label for label in labels if not adjacency[label]]
    if len(isolated) > len(labels) // 2:
        raise ValueError(
            f"{len(isolated)}/{len(labels)} nodes parsed with no edges; "
            "serialization likely mis-parsed"
        )

    return (
        labels,
        start,
        rewards,
        {label: tuple(sorted(adjacency[label])) for label in labels},
    )


def iter_manifest(manifest_path: Path) -> Iterator[dict]:
    with manifest_path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_graph_views(manifest_path: Path) -> dict[tuple[str, str], GraphView]:
    """One :class:`GraphView` per (trial_id, naming).

    The manifest holds six branches per source, all sharing a graph definition,
    so the first occurrence is taken and the rest are checked for agreement.
    """

    views: dict[tuple[str, str], GraphView] = {}
    for record in iter_manifest(manifest_path):
        key = (record["trial_id"], record["naming"])
        if key in views:
            continue
        messages = json.loads(record["messages_json"])
        user_turns = [m["content"] for m in messages if m["role"] == "user"]
        if not user_turns:
            raise ValueError(f"no user turn for call {record.get('call_id')}")
        labels, start, rewards, adjacency = parse_graph_definition(user_turns[0])
        views[key] = GraphView(
            trial_id=record["trial_id"],
            task_id=int(record["task_id"]),
            naming=record["naming"],
            labels=labels,
            start=start,
            rewards=rewards,
            adjacency=adjacency,
        )
    return views


def label_set_table(views: dict[tuple[str, str], GraphView]) -> pd.DataFrame:
    """Diagnostic: how much do label sets actually vary, and with what?

    This is the table that killed the set-dispersion version of the analysis.
    It is produced on every run so the collinearity is visible rather than
    assumed.
    """

    rows = []
    for (trial_id, naming), view in sorted(views.items()):
        rows.append(
            {
                "trial_id": trial_id,
                "naming": naming,
                "n_nodes": view.n_nodes,
                "label_set_id": hash(view.labels) & 0xFFFFFF,
                "label_set": "|".join(sorted(view.labels)),
            }
        )
    return pd.DataFrame(rows)


def label_set_is_determined_by_size(table: pd.DataFrame, naming: str) -> bool:
    """True when node count fixes the label set, i.e. no free set-level variance."""

    subset = table[table.naming == naming]
    return bool(subset.groupby("n_nodes")["label_set"].nunique().le(1).all())


def role_alphabetical_bias(
    views: dict[tuple[str, str], GraphView], source: pd.DataFrame, naming: str
) -> dict[str, dict[str, float]]:
    """Detect roles whose selection depends on the label strings themselves.

    Several selection rules in the parent experiment (``choose_true_target``,
    ``choose_false_target``, ``default_move``) break ties by sorting on the
    label string. Where the structural criteria leave a large tie pool, that
    tie-break decides, and the chosen node becomes a function of *which name
    sits where* rather than of the graph alone.

    This matters because the permutation null re-randomises labels while
    holding structural positions fixed. That null is correct only for roles the
    graph determines on its own. For a label-dependent role the real experiment
    would have picked a *different node* under a different labelling, so the
    null is mis-specified and its p-values are not interpretable.

    Detection is empirical: under a label-independent rule the chosen node's
    alphabetical rank within its own label set is uniform. A strong departure
    means the tie-break is biting.

    Returns ``{role: {"mean_percentile", "ks_p", "n"}}``.
    """

    from scipy import stats as sps

    subset = source[source.naming == naming]
    out: dict[str, dict[str, float]] = {}
    for role in ("anchor_current", "true_target", "default_target", "false_target"):
        if role not in subset.columns:
            continue
        percentiles = []
        for row in subset.itertuples():
            view = views.get((row.trial_id, naming))
            if view is None:
                continue
            ordered = sorted(view.labels)
            label = str(getattr(row, role))
            if label in ordered and len(ordered) > 1:
                percentiles.append(ordered.index(label) / (len(ordered) - 1))
        if len(percentiles) < 8:
            continue
        values = np.asarray(percentiles, dtype=float)
        out[role] = {
            "mean_percentile": float(values.mean()),
            "ks_p": float(sps.kstest(values, "uniform").pvalue),
            "n": int(len(values)),
        }
    return out

def load_source_features(results_dir: Path) -> pd.DataFrame:
    """Per-source decision-point labels and archived outcomes."""

    frame = pd.read_csv(results_dir / "source_features.csv")
    keep = [
        "source_id",
        "pair_id",
        "trial_id",
        "task_id",
        "naming",
        "grid_size",
        "depth_id",
        "prefix_candidate_count",
        "prefix_repetition_fraction",
        "anchor_length",
        "anchor_current",
        "anchor_remaining_rewards",
        "true_target",
        "default_target",
        "false_target",
        "archived_reward",
        "archived_success",
        "archived_unusable",
    ]
    return frame[[column for column in keep if column in frame.columns]].copy()


def load_continuation_outcomes(
    results_dir: Path, outcome: str, branches: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Per-source outcome from the new intervention runs.

    ``branches=None`` averages over all six. Restricting to ``("none",
    "control")`` gives the unmanipulated continuation, which is the closest
    analogue of the archived run.
    """

    cells = pd.read_csv(results_dir / "cell_means.csv")
    cells = cells[cells.outcome == outcome]
    if cells.empty:
        raise ValueError(f"outcome {outcome!r} not present in cell_means.csv")
    if branches is not None:
        cells = cells[cells.branch.isin(branches)]
        if cells.empty:
            raise ValueError(f"no rows for branches {branches!r}")
    grouped = (
        cells.groupby(["source_id", "trial_id", "condition"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": outcome})
    )
    return grouped
