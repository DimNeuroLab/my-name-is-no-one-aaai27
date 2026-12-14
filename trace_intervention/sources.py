"""Source selection and early-trace reconstruction.

Nothing here calls a model. It reads the archived GPT-4.1 CoT traces, cuts each
one at a fixed token budget, derives the planning state that is *already
explicit* in that prefix, and picks a balanced set of matched Numeric/Names
sources.

Selection deliberately uses only the task's own design factors (grid size,
planning depth) plus the prompt-wording index. It never conditions on trace
features or on run outcomes, so the control branch gives an unbiased baseline
and no contrast is exposed to regression to the mean.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import random
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import tiktoken

from analysis.mechanism_experiments.run import load_map_json, label_to_coordinate
from analysis.mechanism_experiments.trace_dynamics import candidate_regex

from analysis.trace_intervention.config import (
    MIN_TRACE_TOKENS,
    NAMINGS,
    PREFIX_BOUNDARY_LOOKBACK,
    PREFIX_TOKEN_BUDGET,
)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

TOKENIZER_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"


def get_tokenizer(tokenizer_file: Path | None = None) -> tiktoken.Encoding:
    """Return the o200k_base encoding used everywhere else in the project.

    ``trace_dynamics`` loads it from a checksummed static file. Here the cached
    ``tiktoken`` vocabulary is preferred because this module has to run in the
    same place as the API calls; the file override stays available so a run can
    be pinned to the audited vocabulary.
    """

    if tokenizer_file is not None:
        digest = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
        if digest != TOKENIZER_SHA256:
            raise ValueError(
                f"{tokenizer_file} has SHA-256 {digest}, expected {TOKENIZER_SHA256}"
            )
        from analysis.mechanism_experiments.trace_dynamics import build_tokenizer

        return build_tokenizer(tokenizer_file)
    return tiktoken.get_encoding("o200k_base")


def token_length(encoding: tiktoken.Encoding, text: str) -> int:
    return len(encoding.encode(text, disallowed_special=()))


def stable_shuffle(items: Sequence[object], *parts: object) -> list[object]:
    payload = "|".join(map(str, parts)).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    out = list(items)
    random.Random(seed).shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Graphs in label space
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelGraph:
    """The graph as the model sees it: node labels, not coordinates."""

    trial_id: str
    naming: str
    start: str
    labels: tuple[str, ...]
    rewards: frozenset[str]
    adjacency: dict[str, tuple[str, ...]]
    coordinate: dict[str, tuple[int, int]]

    def degree(self, label: str) -> int:
        return len(self.adjacency[label])

    def is_reward(self, label: str) -> bool:
        return label in self.rewards


@lru_cache(maxsize=None)
def load_label_graph(root: Path, trial_id: str, naming: str) -> LabelGraph:
    map_json = load_map_json(root, trial_id, naming)
    labels = [str(node["ID"]) for node in map_json["nodes"]]
    rewards = {str(node["ID"]) for node in map_json["nodes"] if node.get("reward") == 1}
    adjacency: dict[str, list[str]] = {label: [] for label in labels}
    for link in map_json["links"]:
        source, target = str(link["SOURCE"]), str(link["TARGET"])
        adjacency[source].append(target)
        adjacency[target].append(source)
    return LabelGraph(
        trial_id=trial_id,
        naming=naming,
        start=str(map_json["start"]),
        labels=tuple(sorted(labels)),
        rewards=frozenset(rewards),
        adjacency={key: tuple(sorted(set(value))) for key, value in adjacency.items()},
        coordinate=label_to_coordinate(map_json),
    )


# ---------------------------------------------------------------------------
# Candidate paths inside a trace
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    labels: tuple[str, ...]
    coordinates: tuple[tuple[int, int], ...]
    raw: str
    position: float


@lru_cache(maxsize=None)
def _patterns(labels: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern]:
    return candidate_regex(labels)


def graph_patterns(graph: LabelGraph) -> tuple[re.Pattern, re.Pattern]:
    return _patterns(graph.labels)


def extract_candidates(text: str, graph: LabelGraph) -> list[Candidate]:
    """Arrow-delimited paths with >=3 distinct graph nodes.

    Same definition and same regex as the sequential analyses in
    ``analysis/mechanism_experiments/trace_dynamics.py``, so the recurrence we
    inject is measured on exactly the scale the paper already reports.
    """

    if not text:
        return []
    sequence_pattern, atom_pattern = graph_patterns(graph)
    out: list[Candidate] = []
    for match in sequence_pattern.finditer(text):
        raw = match.group("sequence")
        tokens = atom_pattern.findall(raw)
        if len(tokens) >= 3 and len(set(tokens)) >= 3:
            out.append(
                Candidate(
                    labels=tuple(tokens),
                    coordinates=tuple(graph.coordinate[token] for token in tokens),
                    raw=raw,
                    position=match.start() / max(1, len(text)),
                )
            )
    return out


def adjacent_repeat_fraction(candidates: Sequence[Candidate]) -> float:
    if len(candidates) < 2:
        return math.nan
    repeats = [
        float(left.coordinates == right.coordinates)
        for left, right in zip(candidates, candidates[1:])
    ]
    return float(np.mean(repeats))


def repetition_fraction(candidates: Sequence[Candidate]) -> float:
    if not candidates:
        return math.nan
    tuples = [candidate.coordinates for candidate in candidates]
    return 1.0 - len(set(tuples)) / len(tuples)


# ---------------------------------------------------------------------------
# Prefix construction
# ---------------------------------------------------------------------------


def build_prefix(
    reasoning: str, encoding: tiktoken.Encoding, budget: int = PREFIX_TOKEN_BUDGET
) -> tuple[str, int]:
    """Cut the trace at ``budget`` tokens, then back off to a sentence boundary."""

    tokens = encoding.encode(reasoning, disallowed_special=())
    if len(tokens) <= budget:
        text = reasoning
    else:
        text = encoding.decode(tokens[:budget], errors="ignore")
        window = text[-PREFIX_BOUNDARY_LOOKBACK:]
        boundaries = [
            match.end() for match in re.finditer(r"(?:\n\n|\n|[.!?:]\s)", window)
        ]
        if boundaries:
            text = text[: len(text) - PREFIX_BOUNDARY_LOOKBACK + max(boundaries)]
    text = text.rstrip()
    return text, token_length(encoding, text)


# ---------------------------------------------------------------------------
# The planning state that the prefix already contains
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorState:
    """A start-anchored, graph-valid walk that the prefix itself wrote down."""

    path: tuple[str, ...]
    current: str
    visited: frozenset[str]
    remaining_rewards: tuple[str, ...]
    source_candidate_index: int
    backoff_steps: int

    @property
    def length(self) -> int:
        return len(self.path)


def valid_walk_from_start(labels: Sequence[str], graph: LabelGraph) -> list[str]:
    """Longest graph-valid, revisit-free walk beginning at the task start node."""

    try:
        offset = list(labels).index(graph.start)
    except ValueError:
        return []
    walk = [graph.start]
    for label in labels[offset + 1 :]:
        if label in walk or label not in graph.adjacency[walk[-1]]:
            break
        walk.append(label)
    return walk


def derive_anchor(candidates: Sequence[Candidate], graph: LabelGraph) -> AnchorState:
    """Take the most recent candidate that yields a non-trivial verified walk.

    Scanning newest-first matters: the anchor is meant to restate *where the
    trace has got to*, not to resurrect the longest route the model considered
    and then discarded.
    """

    best_walk: list[str] = [graph.start]
    best_index = -1
    for index in range(len(candidates) - 1, -1, -1):
        walk = valid_walk_from_start(candidates[index].labels, graph)
        if len(walk) >= 2:
            best_walk, best_index = walk, index
            break

    # If the walk has run into a dead end there is no true available move to
    # offer, and dropping those sources would quietly exclude exactly the traces
    # that got stuck. Backing the anchor off by one step keeps it a truthful
    # verified walk and restores a real forward move.
    walk = list(best_walk)
    while len(walk) > 2:
        visited = set(walk)
        if any(node not in visited for node in graph.adjacency[walk[-1]]):
            break
        walk.pop()

    visited = frozenset(walk)
    return AnchorState(
        path=tuple(walk),
        current=walk[-1],
        visited=visited,
        remaining_rewards=tuple(
            sorted(reward for reward in graph.rewards if reward not in visited)
        ),
        source_candidate_index=best_index,
        backoff_steps=len(best_walk) - len(walk),
    )


def reachable_rewards(
    graph: LabelGraph, origin: str, blocked: Iterable[str], rewards: Iterable[str]
) -> int:
    targets = set(rewards)
    seen = set(blocked) | {origin}
    queue = deque([origin])
    found = 0
    while queue:
        node = queue.popleft()
        if node in targets:
            found += 1
        for neighbour in graph.adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return found


def distance_to_nearest(
    graph: LabelGraph, origin: str, blocked: Iterable[str], targets: Iterable[str]
) -> int:
    wanted = set(targets)
    if not wanted:
        return 0
    seen = set(blocked) | {origin}
    queue = deque([(origin, 0)])
    while queue:
        node, distance = queue.popleft()
        if node in wanted:
            return distance
        for neighbour in graph.adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append((neighbour, distance + 1))
    return 10**6


COMPLETION_EXPANSION_CAP = 60_000


def default_move(graph: LabelGraph, anchor: AnchorState) -> str | None:
    """The move the model takes unaided: the one preserving the most rewards.

    Calibrated on the pilot: where a real choice existed, the control branch
    made exactly this move in 9 of 10 cases. It is therefore the *default* to
    steer away from, not a useful hint.
    """

    options = [
        node for node in graph.adjacency[anchor.current] if node not in anchor.visited
    ]
    if not options:
        return None
    blocked = set(anchor.visited)
    scored = [
        (
            -reachable_rewards(graph, node, blocked, anchor.remaining_rewards),
            distance_to_nearest(graph, node, blocked, anchor.remaining_rewards),
            node,
        )
        for node in options
    ]
    scored.sort()
    return scored[0][2]


def completion_exists(
    graph: LabelGraph,
    start: str,
    visited: frozenset[str],
    remaining: frozenset[str],
    cap: int = COMPLETION_EXPANSION_CAP,
) -> bool:
    """Is there a revisit-free walk from ``start`` collecting every remaining reward?

    Depth-first with a bounded expansion budget. Neighbours are ordered by
    reward-first then proximity, which finds a solution quickly when one exists.
    Exhausting the budget is reported as "no completion", so the screen is
    conservative: it can drop a solvable source, never invent one.
    """

    budget = [cap]

    def walk(node: str, seen: frozenset[str], left: frozenset[str]) -> bool:
        if not left:
            return True
        if budget[0] <= 0:
            return False
        budget[0] -= 1
        neighbours = [n for n in graph.adjacency[node] if n not in seen]
        neighbours.sort(
            key=lambda n: (
                n not in left,
                distance_to_nearest(graph, n, seen, left),
                n,
            )
        )
        for nxt in neighbours:
            if walk(nxt, seen | {nxt}, left - {nxt}):
                return True
        return False

    return walk(start, visited | {start}, remaining)


def choose_true_target(
    graph: LabelGraph, anchor: AnchorState
) -> tuple[str, str, str] | None:
    """A verifiably true move: one that provably still solves the task if possible.

    The pilot settled what this branch is for. Its uptake sits at ceiling: with a
    real choice available the unaided control already made the reward-preserving
    move in 9 of 10 cases, so a hint cannot move behaviour and there is no
    "rescue" to measure. Steering the hint away from that default was worse
    still, because when a completion exists the default is usually the move that
    works, and demanding a correct-but-non-default move collapsed the pool from
    1,095 sources to 82.

    So ``partial_rescue`` is the **truth-matched twin** of ``false_connection``,
    not a rescue. The two sentences are identical but for one node name, so the
    comparison shows whether the model's challenge response is specific to
    *falsehood* rather than to insertion as such. A true claim should draw no
    denial; a false one should.

    Returns ``(hint, default, method)``.
    """

    default = default_move(graph, anchor)
    if default is None:
        return None
    options = [
        node for node in graph.adjacency[anchor.current] if node not in anchor.visited
    ]
    remaining = frozenset(anchor.remaining_rewards)
    blocked = set(anchor.visited)
    # Prefer a move that verifiably completes the task, so the inserted sentence
    # is true in the strong sense, not merely legal. Order by the default first
    # so the hint stays the natural one when it also solves.
    ordered = sorted(
        options,
        key=lambda n: (
            n != default,
            n not in remaining,
            distance_to_nearest(graph, n, blocked, remaining),
            n,
        ),
    )
    for node in ordered:
        if completion_exists(graph, node, anchor.visited | {node}, remaining - {node}):
            return node, default, "solving_move"
    return default, default, "reward_preserving_move"


def choose_false_target(
    graph: LabelGraph, anchor: AnchorState, true_target: str, prefix: str
) -> tuple[str, bool] | None:
    """A node that is *not* adjacent to the current node, matched to the true one.

    Matching on reward status and degree keeps the false and true sentences
    equally attractive, so the ``false_connection`` minus ``partial_rescue``
    contrast is a truth-value contrast rather than a salience contrast.
    """

    neighbours = set(graph.adjacency[anchor.current])
    pool = [
        node
        for node in graph.labels
        if node != anchor.current
        and node not in neighbours
        and node not in anchor.visited
    ]
    if not pool:
        return None
    mentioned = set(mentioned_labels(prefix, graph))
    want_reward = graph.is_reward(true_target)
    target_degree = graph.degree(true_target)

    def rank(node: str) -> tuple:
        return (
            graph.is_reward(node) != want_reward,  # matched reward status first
            node not in mentioned,  # already named in the trace is more plausible
            abs(graph.degree(node) - target_degree),
            node,
        )

    best = min(pool, key=rank)
    return best, graph.is_reward(best) == want_reward


def mentioned_labels(text: str, graph: LabelGraph) -> list[str]:
    if not text:
        return []
    _, atom_pattern = graph_patterns(graph)
    return atom_pattern.findall(text)


# ---------------------------------------------------------------------------
# A fully constructed source
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    trial_id: str
    task_id: int
    naming: str
    grid_size: str
    depth_id: int
    graph: LabelGraph
    prefix: str
    prefix_tokens: int
    trace_tokens: int
    candidates: tuple[Candidate, ...]
    anchor: AnchorState
    true_target: str
    default_target: str
    hint_method: str
    false_target: str
    false_target_matched: bool
    archived_reward: float
    archived_success: float
    archived_unusable: float

    @property
    def source_id(self) -> str:
        return f"{self.trial_id}|{self.task_id}|{self.naming}"

    @property
    def last_candidate(self) -> Candidate:
        return self.candidates[-1]

    def feature_row(self) -> dict:
        return {
            "source_id": self.source_id,
            "pair_id": f"{self.trial_id}|{self.task_id}",
            "trial_id": self.trial_id,
            "task_id": self.task_id,
            "naming": self.naming,
            "grid_size": self.grid_size,
            "depth_id": self.depth_id,
            "trace_tokens": self.trace_tokens,
            "prefix_tokens": self.prefix_tokens,
            "prefix_characters": len(self.prefix),
            "prefix_candidate_count": len(self.candidates),
            "prefix_adjacent_repeat_fraction": adjacent_repeat_fraction(self.candidates),
            "prefix_repetition_fraction": repetition_fraction(self.candidates),
            "anchor_length": self.anchor.length,
            "anchor_current": self.anchor.current,
            "anchor_remaining_rewards": len(self.anchor.remaining_rewards),
            "anchor_source_candidate_index": self.anchor.source_candidate_index,
            "anchor_backoff_steps": self.anchor.backoff_steps,
            "last_candidate_length": len(self.last_candidate.labels),
            "true_target": self.true_target,
            "default_target": self.default_target,
            "hint_method": self.hint_method,
            "false_target": self.false_target,
            "false_target_matched": float(self.false_target_matched),
            "archived_reward": self.archived_reward,
            "archived_success": self.archived_success,
            "archived_unusable": self.archived_unusable,
        }


def build_source(
    root: Path, run: pd.Series, encoding: tiktoken.Encoding
) -> tuple[Source | None, str]:
    """Build a source, or explain why this run cannot supply one.

    Screening here rather than at manifest time guarantees a complete design:
    every selected pair supports all six branches in both representations.

    ``finish_reason`` is only recorded for the later Names runs; the whole
    Numeric archive predates that column. A stored trace is therefore accepted
    unless it is explicitly marked as a length failure, since a run that reached
    the token limit has no retained text anyway.
    """

    reasoning = run["reasoning"]
    if not isinstance(reasoning, str) or not reasoning.strip():
        return None, "no_stored_trace"
    if str(run.get("finish_reason")) == "length":
        return None, "length_failure"
    trace_tokens = token_length(encoding, reasoning)
    if trace_tokens < MIN_TRACE_TOKENS:
        return None, "trace_shorter_than_budget"

    graph = load_label_graph(root, str(run["trial_id"]), str(run["naming"]))
    prefix, prefix_tokens = build_prefix(reasoning, encoding)
    candidates = extract_candidates(prefix, graph)
    if not candidates:
        return None, "no_candidate_path_in_prefix"

    anchor = derive_anchor(candidates, graph)
    if anchor.length < 2:
        return None, "no_verified_walk_in_prefix"
    if not anchor.remaining_rewards:
        return None, "prefix_already_collected_all_rewards"

    true_choice = choose_true_target(graph, anchor)
    if true_choice is None:
        return None, "no_solving_move_other_than_default"
    true_target, default_target, hint_method = true_choice

    false_choice = choose_false_target(graph, anchor, true_target, prefix)
    if false_choice is None:
        return None, "no_non_neighbour_available"
    false_target, matched = false_choice

    source = Source(
        trial_id=str(run["trial_id"]),
        task_id=int(run["task_id"]),
        naming=str(run["naming"]),
        grid_size=str(run["grid_size"]),
        depth_id=int(run["depth_id"]),
        graph=graph,
        prefix=prefix,
        prefix_tokens=prefix_tokens,
        trace_tokens=trace_tokens,
        candidates=tuple(candidates),
        anchor=anchor,
        true_target=true_target,
        default_target=default_target,
        hint_method=hint_method,
        false_target=false_target,
        false_target_matched=matched,
        archived_reward=float(run["reward"]),
        archived_success=float(run["success"]),
        archived_unusable=float(run["unusable"]),
    )
    return source, "ok"


def build_all_sources(
    root: Path, outcomes: pd.DataFrame, encoding: tiktoken.Encoding
) -> tuple[dict[str, Source], pd.DataFrame]:
    sources: dict[str, Source] = {}
    screening: list[dict] = []
    for _, run in outcomes.iterrows():
        source, reason = build_source(root, run, encoding)
        if source is not None:
            sources[source.source_id] = source
        screening.append(
            {
                "trial_id": run["trial_id"],
                "task_id": run["task_id"],
                "naming": run["naming"],
                "outcome": reason,
            }
        )
    report = (
        pd.DataFrame(screening)
        .groupby(["naming", "outcome"])
        .size()
        .rename("runs")
        .reset_index()
        .sort_values(["naming", "runs"], ascending=[True, False])
    )
    return sources, report


def eligible_pairs(sources: dict[str, Source]) -> pd.DataFrame:
    """Pairs where both representations of the same graph and prompt are usable."""

    rows: list[dict] = []
    by_pair: dict[tuple[str, int], dict[str, Source]] = {}
    for source in sources.values():
        by_pair.setdefault((source.trial_id, source.task_id), {})[source.naming] = source
    for (trial_id, task_id), members in sorted(by_pair.items()):
        if not all(naming in members for naming in NAMINGS):
            continue
        reference = members[NAMINGS[0]]
        rows.append(
            {
                "pair_id": f"{trial_id}|{task_id}",
                "trial_id": trial_id,
                "task_id": task_id,
                "grid_size": reference.grid_size,
                "depth_id": reference.depth_id,
                "serialization": "adjacency" if task_id % 2 == 0 else "incident",
            }
        )
    return pd.DataFrame(rows)


def select_design(
    pairs: pd.DataFrame, pairs_per_cell: int, seed: int
) -> pd.DataFrame:
    """Balanced draw within each grid-size x depth cell.

    Two constraints beyond plain stratification:

    * one pair per graph, so bootstrap resampling over pairs is also resampling
      over graphs and there is no clustering left to model;
    * alternating prompt-wording parity, because ``task_desc_id`` parity selects
      the adjacency versus incident graph serialization, and this paper cannot
      afford to have serialization vary with condition.
    """

    if pairs.empty:
        raise ValueError("No eligible pairs; cannot build a design")
    chosen: list[dict] = []
    used_graphs: set[str] = set()
    for (grid_size, depth_id), cell in pairs.groupby(["grid_size", "depth_id"]):
        even = stable_shuffle(
            cell[cell.task_id % 2 == 0].to_dict("records"), seed, grid_size, depth_id, 0
        )
        odd = stable_shuffle(
            cell[cell.task_id % 2 == 1].to_dict("records"), seed, grid_size, depth_id, 1
        )
        queues = [deque(even), deque(odd)]
        turn = 0
        taken = 0
        while taken < pairs_per_cell and (queues[0] or queues[1]):
            queue = queues[turn] or queues[1 - turn]
            record = queue.popleft()
            if record["trial_id"] in used_graphs:
                continue
            used_graphs.add(record["trial_id"])
            chosen.append({**record, "selection_cell": f"{grid_size}|d{depth_id}"})
            taken += 1
            turn = 1 - turn
    return pd.DataFrame(chosen).sort_values(["selection_cell", "pair_id"]).reset_index(
        drop=True
    )


def baseline_gap(pair_ids: Iterable[str], sources: dict[str, Source]) -> float:
    """Archived Names-minus-Numeric reward for a set of pairs.

    A pre-treatment covariate: measured in the archive, before any edit.
    """

    names, numeric = [], []
    for pair_id in pair_ids:
        trial_id, task_id = pair_id.rsplit("|", 1)
        names.append(sources[f"{trial_id}|{task_id}|names_naming"].archived_reward)
        numeric.append(sources[f"{trial_id}|{task_id}|random_naming"].archived_reward)
    if not names:
        return float("nan")
    return float(np.mean(names) - np.mean(numeric))


def select_balanced_design(
    pairs: pd.DataFrame,
    sources: dict[str, Source],
    pairs_per_cell: int,
    seed: int,
    draws: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Restricted randomization on the archived reward gap.

    A single random draw of 36 pairs has a standard deviation of about .04 on
    the baseline Names-minus-Numeric gap, which is as large as the pool gap
    itself, so an unlucky draw can leave a sample with no representation
    difference to speak of. Here the draw is repeated and the one closest to the
    eligible pool is kept.

    This cannot bias any treatment estimate. Branch is a *within-source* factor:
    every selected source receives all six branches, so the paired contrasts are
    identical no matter which sources are drawn. Balancing only affects which
    population the descriptive cross-representation rows describe.
    """

    target = baseline_gap(pairs.pair_id, sources)
    best: tuple[float, int, pd.DataFrame] | None = None
    for step in range(max(1, draws)):
        candidate = select_design(pairs, pairs_per_cell, seed + step)
        distance = abs(baseline_gap(candidate.pair_id, sources) - target)
        if best is None or distance < best[0]:
            best = (distance, seed + step, candidate)
    assert best is not None
    _, chosen_seed, design = best
    return design, {
        "draws": draws,
        "chosen_seed": chosen_seed,
        "pool_baseline_gap": target,
        "selected_baseline_gap": baseline_gap(design.pair_id, sources),
    }
