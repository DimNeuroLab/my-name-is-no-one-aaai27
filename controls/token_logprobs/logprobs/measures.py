"""Per-position measures computed from the top-k distribution.

Every primary measure is a property of the distribution *restricted to graph
labels and renormalised*. That restriction is what makes Names and Numeric
comparable: both conditions then answer the same question — "given that a node
goes here, which one?" — over label sets of the same size. Unrestricted
surprisal is reported too, but only as a diagnostic, because it is dominated by
pretraining frequency differences between names and digits.

Measure summary
---------------
``node_mass``          probability that *some* graph label comes next.
``node_entropy``       uncertainty over *which* label, renormalised. Comparable.
``adjacency_mass``     share of node mass on a legally reachable node. Primary.
``top1_is_adjacent``   is the model's best guess even a legal move?
``emitted_rank``       rank of what it actually emitted among label candidates.
``coverage``           top-k mass. Guards every entropy against tail truncation.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Mapping, Sequence

from logprobs.tokenization import LabelResolver


@dataclass
class PositionMeasure:
    token_index: int
    label: str
    token: str
    in_route: bool
    prev_label: str | None
    surprisal: float
    coverage: float
    entropy_all: float
    n_candidates: int
    node_mass: float
    node_entropy: float
    n_node_candidates: int
    any_candidate_ambiguous: bool
    ambiguous_mass: float
    adjacency_mass: float
    top1_label: str | None
    top1_is_adjacent: bool
    emitted_is_adjacent: bool
    emitted_rank: int
    n_legal_moves: int

    def as_dict(self) -> dict:
        return asdict(self)


def _probs(entries: Sequence[dict]) -> list[tuple[str, float]]:
    return [(entry["token"], math.exp(entry["logprob"])) for entry in entries]


def _entropy(weights: Sequence[float]) -> float:
    total = sum(weights)
    if total <= 0:
        return float("nan")
    out = 0.0
    for weight in weights:
        if weight > 0:
            p = weight / total
            out -= p * math.log(p)
    return out


def measure_position(
    entry: dict,
    label: str,
    token_index: int,
    resolver: LabelResolver,
    adjacency: Mapping[str, Sequence[str]],
    in_route: bool = False,
    prev_label: str | None = None,
) -> PositionMeasure:
    """Measure one position at which a label's first token was emitted."""

    top = entry.get("top_logprobs") or []
    pairs = _probs(top)
    coverage = sum(p for _, p in pairs)

    # Collapse candidates onto labels. A token that could begin several labels
    # contributes its mass to each; the renormalisation below keeps the result
    # a proper distribution over labels.
    label_weight: dict[str, float] = {}
    ambiguous = False
    ambiguous_weight = 0.0
    for token, prob in pairs:
        resolved = resolver.resolve(token)
        if not resolved:
            continue
        if len(resolved) > 1:
            # The token has not yet picked a node: " 1" is still live for 1 and
            # for 10-19. Mass-weighting this matters, because a binary "some
            # candidate was ambiguous" flag fires on almost every position once
            # the top-20 list is long.
            ambiguous = True
            ambiguous_weight += prob
        share = prob / len(resolved)
        for candidate in resolved:
            label_weight[candidate] = label_weight.get(candidate, 0.0) + share

    node_mass = sum(label_weight.values())
    node_entropy = _entropy(list(label_weight.values())) if label_weight else float("nan")

    legal = set(adjacency.get(prev_label, ())) if prev_label else set()
    if legal and node_mass > 0:
        adjacency_mass = sum(w for l, w in label_weight.items() if l in legal) / node_mass
    else:
        adjacency_mass = float("nan")

    top1_label = max(label_weight, key=label_weight.get) if label_weight else None
    ranked = sorted(label_weight, key=label_weight.get, reverse=True)
    emitted_rank = ranked.index(label) + 1 if label in ranked else -1

    return PositionMeasure(
        token_index=token_index,
        label=label,
        token=entry.get("token", ""),
        in_route=in_route,
        prev_label=prev_label,
        surprisal=-float(entry["logprob"]),
        coverage=coverage,
        entropy_all=_entropy([p for _, p in pairs]),
        n_candidates=len(pairs),
        node_mass=node_mass,
        node_entropy=node_entropy,
        n_node_candidates=len(label_weight),
        any_candidate_ambiguous=ambiguous,
        ambiguous_mass=(ambiguous_weight / node_mass) if node_mass > 0 else float("nan"),
        adjacency_mass=adjacency_mass,
        top1_label=top1_label,
        top1_is_adjacent=bool(top1_label in legal) if legal and top1_label else False,
        emitted_is_adjacent=bool(label in legal) if legal else False,
        emitted_rank=emitted_rank,
        n_legal_moves=len(legal),
    )


def measure_completion(
    content: Sequence[dict],
    labels: Sequence[str],
    adjacency: Mapping[str, Sequence[str]],
    resolver: "LabelResolver | None" = None,
) -> list[PositionMeasure]:
    """Measure every label emission in one completion.

    ``resolver`` should be built once per label set with real first tokens; the
    default falls back to string prefixes, which is wrong for numeric labels.
    """

    from logprobs.align import extract_tokens, find_label_hits

    if resolver is None:
        resolver = LabelResolver.build(labels)
    hits, _ = find_label_hits(extract_tokens(content), labels)
    out = []
    for hit in hits:
        if hit.first_token_index >= len(content):
            continue
        out.append(
            measure_position(
                content[hit.first_token_index],
                label=hit.label,
                token_index=hit.first_token_index,
                resolver=resolver,
                adjacency=adjacency,
                in_route=hit.in_route,
                prev_label=hit.prev_label,
            )
        )
    return out


def summarise(
    positions: Sequence[PositionMeasure], min_coverage: float = 0.90
) -> dict[str, float]:
    """Aggregate one completion to a row.

    Positions whose top-k mass falls below ``min_coverage`` are dropped from the
    entropy summaries: with a truncated tail their entropy is a lower bound of
    unknown tightness, and averaging those in would bias the comparison toward
    whichever condition happens to have flatter distributions.
    """

    if not positions:
        return {"n_label_positions": 0.0}

    route = [p for p in positions if p.in_route and p.n_legal_moves > 0]
    good = [p for p in positions if p.coverage >= min_coverage]
    good_route = [p for p in route if p.coverage >= min_coverage]

    def mean(values):
        values = [v for v in values if v == v]
        return sum(values) / len(values) if values else float("nan")

    return {
        "n_label_positions": float(len(positions)),
        "n_route_positions": float(len(route)),
        "n_high_coverage": float(len(good)),
        "mean_coverage": mean([p.coverage for p in positions]),
        "mean_surprisal": mean([p.surprisal for p in positions]),
        "mean_node_mass": mean([p.node_mass for p in good]),
        "mean_node_entropy": mean([p.node_entropy for p in good]),
        "mean_entropy_all": mean([p.entropy_all for p in good]),
        "any_candidate_ambiguous_rate": mean(
            [1.0 if p.any_candidate_ambiguous else 0.0 for p in positions]
        ),
        "mean_ambiguous_mass": mean([p.ambiguous_mass for p in good]),
        "mean_route_ambiguous_mass": mean([p.ambiguous_mass for p in good_route]),
        # Primary outcomes.
        "mean_adjacency_mass": mean([p.adjacency_mass for p in good_route]),
        "top1_adjacent_rate": mean(
            [1.0 if p.top1_is_adjacent else 0.0 for p in good_route]
        ),
        "emitted_adjacent_rate": mean(
            [1.0 if p.emitted_is_adjacent else 0.0 for p in route]
        ),
        "mean_emitted_rank": mean(
            [float(p.emitted_rank) for p in route if p.emitted_rank > 0]
        ),
        "mean_route_node_entropy": mean([p.node_entropy for p in good_route]),
    }
