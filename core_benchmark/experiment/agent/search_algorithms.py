from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import time
from typing import Dict, FrozenSet, List, Tuple

import networkx as nx
from experiment.task.thinkahead_maps.map import Map


# state: (current position, visited nodes, remaining rewards to collect)
State = Tuple[int, FrozenSet[int], FrozenSet[int]]


@dataclass
class SearchRunResult:
    algorithm: str
    success: bool
    expansions: int
    generated_states: int
    unique_states: int
    max_frontier_size: int
    elapsed_seconds: float
    max_exp: int
    path: List[int]
    path_length: int
    rewards_collected: int
    rewards_total: int
    terminated_reason: str


def _reconstruct_path(state: State, parents: Dict[State, State | None]) -> List[int]:
    chain: List[int] = []
    current: State | None = state
    while current is not None:
        chain.append(current[0])
        current = parents.get(current)
    chain.reverse()
    return chain


def _is_better_candidate(candidate: State, incumbent: State | None, rewards_total: int) -> bool:
    if incumbent is None:
        return True
    cand_collected = rewards_total - len(candidate[2])
    inc_collected = rewards_total - len(incumbent[2])
    if cand_collected != inc_collected:
        return cand_collected > inc_collected
    return len(candidate[1]) > len(incumbent[1])


def _make_result(
    algorithm: str,
    map_obj: Map,
    max_exp: int,
    success: bool,
    expansions: int,
    generated_states: int,
    max_frontier_size: int,
    start_time: float,
    terminal_state: State,
    parents: Dict[State, State | None],
    terminated_reason: str,
) -> SearchRunResult:
    path = _reconstruct_path(terminal_state, parents)
    rewards_total = len(map_obj.reward_node_ids)
    rewards_collected = rewards_total - len(terminal_state[2])

    return SearchRunResult(
        algorithm=algorithm,
        success=success,
        expansions=expansions,
        generated_states=generated_states,
        unique_states=len(parents),
        max_frontier_size=max_frontier_size,
        elapsed_seconds=time.perf_counter() - start_time,
        max_exp=max_exp,
        path=path,
        path_length=len(path),
        rewards_collected=rewards_collected,
        rewards_total=rewards_total,
        terminated_reason=terminated_reason,
    )


def _finalize(result: SearchRunResult, return_result: bool):
    if return_result:
        return result
    return result.success, result.expansions


def start(m: Map) -> State:
    # initial state, exclude start if reward
    s = m.start_node
    return (s, frozenset([s]), frozenset(r for r in m.reward_node_ids if r != s))


def dist_map(G: nx.Graph, nodes: List[int]) -> Dict[int, Dict[int, int]]:
    #shortest paths for heuristic
    return {n: nx.single_source_shortest_path_length(G, n) for n in nodes}


def h_farthest(pos: int, left: FrozenSet[int], dist: Dict[int, Dict[int, int]]) -> int:
    # heuristic: farthest reward we still need to collect
    if not left:
        return 0

    d = dist.get(pos, {})
    worst = 0
    for r in left:
        val = d.get(r, float("inf"))
        if val > worst:
            worst = val
    return worst


def bfs(m: Map, max_exp: int = 200_000, return_result: bool = False):  # BFS: explore level by level until all rewards collected
    G = m.to_nx()
    s0 = start(m)

    q = deque([s0])
    seen = {s0}
    parents: Dict[State, State | None] = {s0: None}

    exp = 0
    generated_states = 0
    max_frontier_size = 1
    best_state: State | None = s0
    t0 = time.perf_counter()

    while q:
        s = q.popleft()
        pos, visited, left = s

        if _is_better_candidate(s, best_state, len(m.reward_node_ids)):
            best_state = s

        # success: no rewards left to collect
        if not left:
            result = _make_result(
                algorithm="BFS",
                map_obj=m,
                max_exp=max_exp,
                success=True,
                expansions=exp,
                generated_states=generated_states,
                max_frontier_size=max_frontier_size,
                start_time=t0,
                terminal_state=s,
                parents=parents,
                terminated_reason="success",
            )
            return _finalize(result, return_result)

        exp += 1
        if exp > max_exp:
            terminal_state = best_state if best_state is not None else s
            result = _make_result(
                algorithm="BFS",
                map_obj=m,
                max_exp=max_exp,
                success=False,
                expansions=exp,
                generated_states=generated_states,
                max_frontier_size=max_frontier_size,
                start_time=t0,
                terminal_state=terminal_state,
                parents=parents,
                terminated_reason="expansion_budget",
            )
            return _finalize(result, return_result)

        # move to each neighbor
        for nxt in G.neighbors(pos):
            if nxt in visited:
                continue

            v2 = visited | {nxt}
            left2 = left - {nxt} if nxt in left else left
            s2 = (nxt, v2, left2)

            if s2 in seen:
                continue

            seen.add(s2)
            parents[s2] = s
            q.append(s2)
            generated_states += 1

        max_frontier_size = max(max_frontier_size, len(q))

    terminal_state = best_state if best_state is not None else s0
    result = _make_result(
        algorithm="BFS",
        map_obj=m,
        max_exp=max_exp,
        success=False,
        expansions=exp,
        generated_states=generated_states,
        max_frontier_size=max_frontier_size,
        start_time=t0,
        terminal_state=terminal_state,
        parents=parents,
        terminated_reason="frontier_exhausted",
    )
    return _finalize(result, return_result)


def greedy(m: Map, max_exp: int = 200_000, return_result: bool = False):
    # Greedy best first: expand state closest to goal
    G = m.to_nx()

    node_ids = [n.id for n in m.nodes]
    dist = dist_map(G, node_ids)

    s0 = start(m)

    heap = []
    tie = 0  # break ties in heap

    heapq.heappush(heap, (h_farthest(s0[0], s0[2], dist), tie, s0))

    seen = {s0}
    parents: Dict[State, State | None] = {s0: None}

    exp = 0
    generated_states = 0
    max_frontier_size = 1
    best_state: State | None = s0
    t0 = time.perf_counter()

    while heap:
        _, _, s = heapq.heappop(heap)
        pos, visited, left = s

        if _is_better_candidate(s, best_state, len(m.reward_node_ids)):
            best_state = s

        if not left:
            result = _make_result(
                algorithm="GBFS_farthest",
                map_obj=m,
                max_exp=max_exp,
                success=True,
                expansions=exp,
                generated_states=generated_states,
                max_frontier_size=max_frontier_size,
                start_time=t0,
                terminal_state=s,
                parents=parents,
                terminated_reason="success",
            )
            return _finalize(result, return_result)

        exp += 1
        if exp > max_exp:
            terminal_state = best_state if best_state is not None else s
            result = _make_result(
                algorithm="GBFS_farthest",
                map_obj=m,
                max_exp=max_exp,
                success=False,
                expansions=exp,
                generated_states=generated_states,
                max_frontier_size=max_frontier_size,
                start_time=t0,
                terminal_state=terminal_state,
                parents=parents,
                terminated_reason="expansion_budget",
            )
            return _finalize(result, return_result)

        for nxt in G.neighbors(pos):
            if nxt in visited:
                continue

            v2 = visited | {nxt}
            left2 = left - {nxt} if nxt in left else left
            s2 = (nxt, v2, left2)

            if s2 in seen:
                continue

            seen.add(s2)
            parents[s2] = s
            generated_states += 1

            tie += 1
            heapq.heappush(heap, (h_farthest(nxt, left2, dist), tie, s2))

        max_frontier_size = max(max_frontier_size, len(heap))

    terminal_state = best_state if best_state is not None else s0
    result = _make_result(
        algorithm="GBFS_farthest",
        map_obj=m,
        max_exp=max_exp,
        success=False,
        expansions=exp,
        generated_states=generated_states,
        max_frontier_size=max_frontier_size,
        start_time=t0,
        terminal_state=terminal_state,
        parents=parents,
        terminated_reason="frontier_exhausted",
    )
    return _finalize(result, return_result)


def astar(m: Map, max_exp: int = 200_000, return_result: bool = False):
    # A*: g(n) + h(n) 
    G = m.to_nx()

    node_ids = [n.id for n in m.nodes]
    dist = dist_map(G, node_ids)

    s0 = start(m)

    heap = []
    c = 0

    best_g = {s0: 0}  
    parents: Dict[State, State | None] = {s0: None}

    h0 = h_farthest(s0[0], s0[2], dist)
    heapq.heappush(heap, (h0, 0, c, s0))

    exp = 0
    generated_states = 0
    max_frontier_size = 1
    best_state: State | None = s0
    t0 = time.perf_counter()

    while heap:
        _, g, _, state = heapq.heappop(heap)

        # skip old entries
        if g != best_g.get(state, float("inf")):
            continue

        pos, visited, rewards = state

        if _is_better_candidate(state, best_state, len(m.reward_node_ids)):
            best_state = state

        if not rewards:
            result = _make_result(
                algorithm="AStar_farthest",
                map_obj=m,
                max_exp=max_exp,
                success=True,
                expansions=exp,
                generated_states=generated_states,
                max_frontier_size=max_frontier_size,
                start_time=t0,
                terminal_state=state,
                parents=parents,
                terminated_reason="success",
            )
            return _finalize(result, return_result)

        exp += 1
        if exp > max_exp:
            terminal_state = best_state if best_state is not None else state
            result = _make_result(
                algorithm="AStar_farthest",
                map_obj=m,
                max_exp=max_exp,
                success=False,
                expansions=exp,
                generated_states=generated_states,
                max_frontier_size=max_frontier_size,
                start_time=t0,
                terminal_state=terminal_state,
                parents=parents,
                terminated_reason="expansion_budget",
            )
            return _finalize(result, return_result)

        for neigh in G.neighbors(pos):
            if neigh in visited:
                continue

            new_visited = visited | {neigh}
            new_rewards = rewards - {neigh} if neigh in rewards else rewards
            new_state = (neigh, new_visited, new_rewards)

            new_g = g + 1
            
            # update if this path is better
            if new_g >= best_g.get(new_state, float("inf")):
                continue

            best_g[new_state] = new_g
            parents[new_state] = state
            generated_states += 1

            c += 1
            f = new_g + h_farthest(neigh, new_rewards, dist)
            heapq.heappush(heap, (f, new_g, c, new_state))

        max_frontier_size = max(max_frontier_size, len(heap))

    terminal_state = best_state if best_state is not None else s0
    result = _make_result(
        algorithm="AStar_farthest",
        map_obj=m,
        max_exp=max_exp,
        success=False,
        expansions=exp,
        generated_states=generated_states,
        max_frontier_size=max_frontier_size,
        start_time=t0,
        terminal_state=terminal_state,
        parents=parents,
        terminated_reason="frontier_exhausted",
    )
    return _finalize(result, return_result)
