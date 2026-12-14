"""Embedding-geometry features for one graph under one label assignment.

The central object is a :class:`GraphGeometry`: a graph's structure expressed in
*position* space, plus a similarity matrix over the label pool it draws from,
plus an assignment mapping positions to labels. Separating the three is what
makes the permutation null cheap and exact — re-randomising the assignment is
an array shuffle, and the structure and label set stay untouched.

Two families of feature come out:

``set_*``
    Properties of the label set alone. Invariant under any reassignment, and in
    this archive a deterministic function of node count, so they are reported
    as diagnostics and must not carry a claim.

everything else
    Conditioned on structural role — which labels are rewards, which are
    adjacent, which compete at the decision point. These vary freely under
    reassignment at fixed node count, and they are what the analysis tests.

The guiding idea is that similarity only matters where the task requires a
distinction. Two names being close is harmless if the nodes are unrelated; it
is potentially costly if the model has to hold them apart to keep a route
straight.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from labelgeom.extract import GraphView


@dataclass(frozen=True)
class GraphGeometry:
    """Structure in position space + similarities in label space."""

    trial_id: str
    naming: str
    label_pool: tuple[str, ...]
    similarity: np.ndarray  # (n_labels, n_labels), cosine, unit-norm inputs
    assignment: np.ndarray  # position -> index into label_pool
    edges: np.ndarray  # (n_edges, 2) position pairs
    start: int  # position
    rewards: np.ndarray  # positions
    decision: dict[str, int]  # role name -> position
    neighbours: tuple[np.ndarray, ...]  # position -> neighbouring positions

    @property
    def n_nodes(self) -> int:
        return len(self.assignment)


def build_geometry(
    view: GraphView,
    embeddings: Mapping[str, np.ndarray],
    decision_labels: Mapping[str, str] | None = None,
) -> GraphGeometry:
    """Express one observed graph as a :class:`GraphGeometry`.

    Positions are the graph's own labels in sorted order, so the observed
    assignment is the identity and permutations are deviations from it.
    """

    labels = tuple(sorted(view.labels))
    index = {label: i for i, label in enumerate(labels)}

    matrix = np.vstack([embeddings[label] for label in labels])
    similarity = matrix @ matrix.T
    np.clip(similarity, -1.0, 1.0, out=similarity)

    edges = np.array(
        [[index[a], index[b]] for a, b in view.edges], dtype=int
    ).reshape(-1, 2)

    neighbours = tuple(
        np.array(sorted(index[n] for n in view.adjacency.get(label, ())), dtype=int)
        for label in labels
    )

    decision: dict[str, int] = {}
    for role, label in (decision_labels or {}).items():
        if isinstance(label, str) and label in index:
            decision[role] = index[label]

    return GraphGeometry(
        trial_id=view.trial_id,
        naming=view.naming,
        label_pool=labels,
        similarity=similarity,
        assignment=np.arange(len(labels)),
        edges=edges,
        start=index[view.start],
        rewards=np.array(sorted(index[r] for r in view.rewards), dtype=int),
        decision=decision,
        neighbours=neighbours,
    )


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------


def _mean_pairwise(similarity: np.ndarray, idx: np.ndarray) -> float:
    if len(idx) < 2:
        return math.nan
    block = similarity[np.ix_(idx, idx)]
    upper = block[np.triu_indices(len(idx), k=1)]
    return float(upper.mean())


def _mean_cross(similarity: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0 or len(right) == 0:
        return math.nan
    return float(similarity[np.ix_(left, right)].mean())


def compute_features(
    geometry: GraphGeometry, assignment: np.ndarray | None = None
) -> dict[str, float]:
    """All geometry features for one assignment of labels to positions."""

    a = geometry.assignment if assignment is None else assignment
    S = geometry.similarity
    n = geometry.n_nodes
    all_labels = a

    out: dict[str, float] = {}

    # --- set level: invariant under reassignment, confounded with size here ---
    out["set_mean_cos"] = _mean_pairwise(S, all_labels)
    centroid = S[np.ix_(all_labels, all_labels)].mean(axis=1)
    out["set_centroid_dispersion"] = float(1.0 - centroid.mean())
    upper = S[np.ix_(all_labels, all_labels)][np.triu_indices(n, k=1)]
    out["set_max_cos"] = float(upper.max()) if upper.size else math.nan
    out["set_cos_sd"] = float(upper.std()) if upper.size else math.nan

    # --- adjacency: are connected nodes confusable with each other? ---
    if len(geometry.edges):
        edge_left = a[geometry.edges[:, 0]]
        edge_right = a[geometry.edges[:, 1]]
        edge_cos = S[edge_left, edge_right]
        out["edge_mean_cos"] = float(edge_cos.mean())
        out["edge_max_cos"] = float(edge_cos.max())
        edge_sum = float(edge_cos.sum())
        total_sum = float(upper.sum())
        n_pairs = upper.size
        n_edges = len(edge_cos)
        n_nonedges = n_pairs - n_edges
        out["nonedge_mean_cos"] = (
            (total_sum - edge_sum) / n_nonedges if n_nonedges > 0 else math.nan
        )
        # Positive = adjacent nodes sit closer in embedding space than
        # non-adjacent ones, i.e. the labels that must be told apart while
        # walking an edge are the confusable ones.
        out["edge_gap"] = out["edge_mean_cos"] - out["nonedge_mean_cos"]
    else:
        for key in ("edge_mean_cos", "edge_max_cos", "nonedge_mean_cos", "edge_gap"):
            out[key] = math.nan

    # --- rewards: are the goal nodes clumped together? ---
    rewards = a[geometry.rewards]
    mask = np.ones(n, dtype=bool)
    mask[geometry.rewards] = False
    nonrewards = a[np.flatnonzero(mask)]
    out["reward_mean_cos"] = _mean_pairwise(S, rewards)
    out["reward_max_cos"] = (
        float(
            S[np.ix_(rewards, rewards)][np.triu_indices(len(rewards), k=1)].max()
        )
        if len(rewards) > 1
        else math.nan
    )
    out["reward_nonreward_cos"] = _mean_cross(S, rewards, nonrewards)
    out["reward_clumping"] = out["reward_mean_cos"] - out["reward_nonreward_cos"]
    out["start_reward_cos"] = _mean_cross(S, np.array([a[geometry.start]]), rewards)

    # --- local confusability around each node's own neighbourhood ---
    local = []
    for position in range(n):
        nbrs = geometry.neighbours[position]
        if len(nbrs) > 1:
            local.append(_mean_pairwise(S, a[nbrs]))
    out["neighbourhood_mean_cos"] = float(np.mean(local)) if local else math.nan
    out["neighbourhood_max_cos"] = float(np.max(local)) if local else math.nan

    # --- the decision point the intervention actually acted on ---
    decision = geometry.decision
    current = decision.get("anchor_current")
    for role in ("true_target", "default_target", "false_target"):
        target = decision.get(role)
        key = f"current_{role.replace('_target', '')}_cos"
        out[key] = (
            float(S[a[current], a[target]])
            if current is not None and target is not None
            else math.nan
        )

    true_pos = decision.get("true_target")
    default_pos = decision.get("default_target")
    false_pos = decision.get("false_target")
    # The two moves the model has to choose between: high similarity means the
    # correct continuation and the tempting one are near-neighbours in label
    # space even though they are different nodes.
    out["true_default_cos"] = (
        float(S[a[true_pos], a[default_pos]])
        if true_pos is not None and default_pos is not None
        else math.nan
    )
    out["true_false_cos"] = (
        float(S[a[true_pos], a[false_pos]])
        if true_pos is not None and false_pos is not None
        else math.nan
    )

    if current is not None:
        nbrs = geometry.neighbours[current]
        out["current_neighbourhood_mean_cos"] = _mean_pairwise(S, a[nbrs])
        out["current_neighbour_max_cos"] = (
            float(S[np.ix_(a[nbrs], a[nbrs])][np.triu_indices(len(nbrs), k=1)].max())
            if len(nbrs) > 1
            else math.nan
        )
    else:
        out["current_neighbourhood_mean_cos"] = math.nan
        out["current_neighbour_max_cos"] = math.nan

    return out


SET_FEATURES = ("set_mean_cos", "set_centroid_dispersion", "set_max_cos", "set_cos_sd")

ROLE_FEATURES = (
    "edge_mean_cos",
    "edge_max_cos",
    "nonedge_mean_cos",
    "edge_gap",
    "reward_mean_cos",
    "reward_max_cos",
    "reward_nonreward_cos",
    "reward_clumping",
    "start_reward_cos",
    "neighbourhood_mean_cos",
    "neighbourhood_max_cos",
    "current_true_cos",
    "current_default_cos",
    "current_false_cos",
    "true_default_cos",
    "true_false_cos",
    "current_neighbourhood_mean_cos",
    "current_neighbour_max_cos",
)

ALL_FEATURES = SET_FEATURES + ROLE_FEATURES


#: Which selection-rule roles each feature depends on. Features that touch a
#: role whose selection is itself a function of the labels cannot be tested by
#: the reassignment permutation null — see ``role_alphabetical_bias``.
FEATURE_ROLE_DEPS: dict[str, tuple[str, ...]] = {
    "current_true_cos": ("anchor_current", "true_target"),
    "current_default_cos": ("anchor_current", "default_target"),
    "current_false_cos": ("anchor_current", "false_target"),
    "true_default_cos": ("true_target", "default_target"),
    "true_false_cos": ("true_target", "false_target"),
    "current_neighbourhood_mean_cos": ("anchor_current",),
    "current_neighbour_max_cos": ("anchor_current",),
}


def features_depending_on(roles: Iterable[str]) -> tuple[str, ...]:
    """Role-level features that touch any of ``roles``."""

    roles = set(roles)
    return tuple(
        name
        for name in ROLE_FEATURES
        if roles & set(FEATURE_ROLE_DEPS.get(name, ()))
    )


def permuted_assignment(geometry: GraphGeometry, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random relabelling: same structure, same label set."""

    return rng.permutation(geometry.assignment)


def degenerate_features(
    geometries: Sequence[GraphGeometry],
    draws: int = 20,
    tolerance: float = 1e-9,
    seed: int = 5,
) -> dict[str, str]:
    """Role features that cannot actually vary under reassignment.

    A feature can be structurally degenerate rather than merely weak. The
    clearest case in this archive is ``true_default_cos``: the "correct" move
    and the model's default move are the *same node* in the large majority of
    graphs, so the feature is ``cos(x, x) = 1`` and carries no information. Such
    features must be dropped rather than tested, because a zero-variance
    regressor yields a meaningless coefficient and pollutes the Holm family.

    Returns ``{feature_name: reason}``.
    """

    rng = np.random.default_rng(seed)
    spread: dict[str, list[float]] = {name: [] for name in ROLE_FEATURES}
    for geometry in geometries:
        base = compute_features(geometry)
        seen = {name: [base[name]] for name in ROLE_FEATURES}
        for _ in range(draws):
            drawn = compute_features(geometry, rng.permutation(geometry.assignment))
            for name in ROLE_FEATURES:
                seen[name].append(drawn[name])
        for name, values in seen.items():
            finite = [v for v in values if math.isfinite(v)]
            spread[name].append(max(finite) - min(finite) if len(finite) > 1 else 0.0)

    out: dict[str, str] = {}
    for name, ranges in spread.items():
        if not ranges:
            out[name] = "no finite values"
            continue
        varying = sum(1 for r in ranges if r > tolerance)
        if varying == 0:
            out[name] = (
                "constant under reassignment in every graph; the roles it "
                "compares are the same node"
            )
        elif varying < 0.25 * len(ranges):
            out[name] = (
                f"varies in only {varying}/{len(ranges)} graphs; "
                "near-degenerate, treat with caution"
            )
    return out


def feature_table(
    geometries: Sequence[GraphGeometry], assignments: Sequence[np.ndarray] | None = None
) -> "np.ndarray":
    """Stack features for a list of graphs into an array (graphs x features)."""

    rows = []
    for i, geometry in enumerate(geometries):
        assignment = None if assignments is None else assignments[i]
        values = compute_features(geometry, assignment)
        rows.append([values[name] for name in ALL_FEATURES])
    return np.asarray(rows, dtype=float)
