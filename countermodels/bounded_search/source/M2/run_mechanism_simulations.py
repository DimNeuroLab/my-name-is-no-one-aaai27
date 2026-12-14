from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

Node = int

@dataclass(frozen=True)
class Params:
    p_edge_drop: float = 0.0
    p_false_edge: float = 0.0
    p_retrieval_omit: float = 0.0
    p_binding_swap: float = 0.0
    visited_cap: int = 10_000
    frontier_cap: int = 10_000
    expansion_cap: int = 500
    heuristic_noise: float = 0.0
    stop_probability: float = 0.0

@dataclass
class Task:
    trial_id: str
    graph: nx.Graph
    start: Node
    rewards: Set[Node]


def load_tasks(map_dir: Path) -> List[Task]:
    tasks: List[Task] = []
    for path in sorted(map_dir.glob('*.json')):
        raw = json.loads(path.read_text())
        g = nx.Graph()
        g.add_nodes_from(int(n['ID']) for n in raw['nodes'])
        g.add_edges_from((int(e['SOURCE']), int(e['TARGET'])) for e in raw['links'])
        rewards = {int(n['ID']) for n in raw['nodes'] if int(n.get('reward', 0)) == 1}
        tasks.append(Task(path.stem, g, int(raw['start']), rewards))
    return tasks


def corrupt_graph(task: Task, p: Params, rng: np.random.Generator) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(task.graph.nodes)
    for u, v in task.graph.edges:
        if rng.random() >= p.p_edge_drop:
            g.add_edge(u, v)
    if p.p_false_edge > 0:
        nodes = list(g.nodes)
        # p_false_edge is interpreted relative to the number of true edges.
        n_add = rng.binomial(max(1, task.graph.number_of_edges()), p.p_false_edge)
        attempts = 0
        while n_add > 0 and attempts < 50_000:
            u, v = rng.choice(nodes, size=2, replace=False)
            u, v = int(u), int(v)
            attempts += 1
            if not g.has_edge(u, v):
                g.add_edge(u, v)
                n_add -= 1
    return g


def noisy_neighbors(g: nx.Graph, pos: Node, p: Params, rng: np.random.Generator) -> List[Node]:
    out = [int(v) for v in g.neighbors(pos) if rng.random() >= p.p_retrieval_omit]
    if out and p.p_binding_swap > 0 and rng.random() < p.p_binding_swap:
        i = int(rng.integers(len(out)))
        out[i] = int(rng.choice(list(g.nodes)))
    return out


def remembered(path: Sequence[Node], cap: int) -> frozenset[Node]:
    if cap <= 0:
        return frozenset()
    return frozenset(path[-cap:])


def validate_path(task: Task, path: Sequence[Node]) -> Tuple[List[Node], int, Optional[str]]:
    if not path:
        return [], 0, 'empty'
    valid = [int(path[0])]
    seen = {int(path[0])}
    err = None
    for nxt in path[1:]:
        nxt = int(nxt)
        if nxt in seen:
            err = 'node_revisited'
            break
        if not task.graph.has_edge(valid[-1], nxt):
            err = 'invalid_connection'
            break
        valid.append(nxt)
        seen.add(nxt)
    collected = len(task.rewards.intersection(valid))
    return valid, collected, err


def simulate(task: Task, p: Params, rng: np.random.Generator) -> dict:
    internal = corrupt_graph(task, p, rng)
    nodes = list(internal.nodes)
    try:
        distances = dict(nx.all_pairs_shortest_path_length(internal))
    except Exception:
        distances = {}

    # Heap state: priority, tie, path, believed remaining rewards.
    tie = itertools.count()
    start_left = frozenset(r for r in task.rewards if r != task.start)
    heap: List[tuple] = [(0.0, next(tie), (task.start,), start_left)]
    seen: Set[Tuple[Node, frozenset, frozenset]] = set()
    best_path: Tuple[Node, ...] = (task.start,)
    best_left = start_left
    expansions = 0
    max_frontier = 1
    terminated = 'frontier_exhausted'

    while heap:
        if expansions >= p.expansion_cap:
            terminated = 'expansion_budget'
            break
        _, _, path, left = heapq.heappop(heap)
        pos = int(path[-1])
        mem = remembered(path, p.visited_cap)
        key = (pos, mem, left)
        if key in seen:
            continue
        seen.add(key)

        if len(left) < len(best_left) or (len(left) == len(best_left) and len(path) > len(best_path)):
            best_path, best_left = path, left
        if not left:
            best_path, best_left = path, left
            terminated = 'success'
            break

        expansions += 1
        if p.stop_probability > 0 and rng.random() < p.stop_probability:
            terminated = 'premature_stop'
            break

        for nxt in noisy_neighbors(internal, pos, p, rng):
            if nxt in mem:
                continue
            left2 = left - {nxt} if nxt in left else left
            path2 = path + (nxt,)
            if left2:
                d = distances.get(nxt, {})
                far = max((d.get(r, 10_000) for r in left2), default=0)
            else:
                far = 0
            score = float(far) + p.heuristic_noise * float(rng.normal())
            heapq.heappush(heap, (score, next(tie), path2, left2))

        if len(heap) > p.frontier_cap:
            heap = heapq.nsmallest(p.frontier_cap, heap)
            heapq.heapify(heap)
        max_frontier = max(max_frontier, len(heap))

    valid, collected, error = validate_path(task, best_path)
    reward = collected / max(1, len(task.rewards))
    usable_path = len(best_path) > 1 and terminated != 'frontier_exhausted'
    no_path = int(not usable_path or (terminated in {'frontier_exhausted', 'expansion_budget'} and collected == 0))
    if no_path:
        reward = 0.0
    success = int(error is None and collected == len(task.rewards) and terminated == 'success')
    first_error_depth = len(valid) if error is not None else np.nan

    return {
        'reward': reward,
        'reward_pct': 100.0 * reward,
        'success': success,
        'no_path': no_path,
        'invalid_path': int(error is not None),
        'error_type': error or '',
        'first_error_depth': first_error_depth,
        'path_length': len(best_path),
        'valid_path_length': len(valid),
        'rewards_collected': collected,
        'rewards_total': len(task.rewards),
        'expansions': expansions,
        'max_frontier': max_frontier,
        'terminated_reason': terminated,
        'path': json.dumps(list(best_path)),
    }


def parameter_grid() -> Dict[str, List[Params]]:
    return {
        'clean': [Params(expansion_cap=500)],
        'uniform_heuristic_noise': [Params(heuristic_noise=x, expansion_cap=500) for x in (0.5, 1.0, 2.0, 4.0)],
        'premature_stopping': [Params(stop_probability=x, expansion_cap=500) for x in (0.002, 0.005, 0.01, 0.02)],
        'edge_storage_noise': [Params(p_edge_drop=x, p_false_edge=x/5, expansion_cap=500) for x in (0.02, 0.05, 0.10, 0.15)],
        'retrieval_noise': [Params(p_retrieval_omit=x, expansion_cap=500) for x in (0.03, 0.07, 0.12, 0.20)],
        'binding_noise': [Params(p_binding_swap=x, expansion_cap=500) for x in (0.01, 0.03, 0.06, 0.10)],
        'visited_memory_cap': [Params(visited_cap=x, expansion_cap=500) for x in (4, 6, 8, 12, 20)],
        'frontier_cap': [Params(frontier_cap=x, expansion_cap=500) for x in (2, 4, 8, 16, 32)],
        'structured_noise_plus_memory': [
            Params(p_edge_drop=d, p_false_edge=d/5, p_retrieval_omit=r, p_binding_swap=b,
                   visited_cap=v, frontier_cap=f, expansion_cap=500)
            for d, r, b, v, f in [
                (0.03,0.05,0.01,12,16),
                (0.05,0.08,0.02,8,12),
                (0.07,0.12,0.03,6,8),
                (0.10,0.16,0.05,4,4),
            ]
        ],
        'search_control_degradation': [
            Params(heuristic_noise=h, frontier_cap=f, expansion_cap=e)
            for h, f, e in [(1.0,32,300),(2.0,16,200),(4.0,8,120),(6.0,4,80)]
        ],
    }


def summarize(runs: pd.DataFrame, numeric_trial_target: Optional[pd.Series] = None) -> pd.DataFrame:
    rows = []
    group_cols = ['family', 'parameter_id']
    for (family, pid), g in runs.groupby(group_cols, sort=False):
        trial = g.groupby('trial_id')['reward_pct'].mean()
        rho_numeric = np.nan
        if numeric_trial_target is not None:
            common = trial.index.intersection(numeric_trial_target.index)
            if len(common) >= 3:
                rho_numeric = float(spearmanr(trial.loc[common], numeric_trial_target.loc[common]).statistic)
        completed = g[g.no_path == 0]
        pjson = g['params'].iloc[0]
        rows.append({
            'family': family,
            'parameter_id': pid,
            'params': pjson,
            'reward_mean': g.reward_pct.mean(),
            'reward_completed_mean': completed.reward_pct.mean() if len(completed) else np.nan,
            'success_rate': g.success.mean(),
            'no_path_rate': g.no_path.mean(),
            'invalid_path_rate': g.invalid_path.mean(),
            'median_first_error_depth': g.first_error_depth.median(),
            'mean_expansions': g.expansions.mean(),
            'rho_vs_numeric_empirical': rho_numeric,
        })
    return pd.DataFrame(rows)


def rank_models(summary: pd.DataFrame) -> pd.DataFrame:
    # Empirical Names targets from names_alignment_summary.csv / report.
    targets = {
        'reward_mean': 63.82,
        'reward_completed_mean': 71.2,
        'success_rate': 0.24,
        'no_path_rate': 0.111,
        'rho_vs_numeric_empirical': 0.428,
        'median_first_error_depth': 21.0,
    }
    scales = {
        'reward_mean': 8.0,
        'reward_completed_mean': 8.0,
        'success_rate': 0.12,
        'no_path_rate': 0.08,
        'rho_vs_numeric_empirical': 0.15,
        'median_first_error_depth': 8.0,
    }
    out = summary.copy()
    terms = []
    for metric, target in targets.items():
        col = ((out[metric] - target) / scales[metric]) ** 2
        col = col.where(out[metric].notna(), 4.0)
        out[f'loss_{metric}'] = col
        terms.append(f'loss_{metric}')
    out['joint_loss'] = out[terms].mean(axis=1)
    out['rank'] = out['joint_loss'].rank(method='min').astype(int)
    return out.sort_values(['rank','joint_loss'])


def empirical_numeric_trial_target(project_root: Path) -> Optional[pd.Series]:
    # combined_df contains trial-level aggregate rows; select GPT-4.1 CoT if available.
    path = project_root / 'analysis/data/combined_df.csv'
    if not path.exists():
        return None
    df = pd.read_csv(path)
    mask = df['model'].astype(str).str.contains('gpt-4.1', case=False, na=False) & (df['strategy'].astype(str) == 'CoT')
    sub = df[mask]
    if sub.empty:
        return None
    return sub.groupby('TrialID')['percentage_total_rewards_collected_in_valid_segment'].mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[4] / 'core_benchmark')
    ap.add_argument('--repetitions', type=int, default=20)
    ap.add_argument('--seed', type=int, default=20260719)
    ap.add_argument('--output-dir', type=Path, default=None)
    args = ap.parse_args()

    root = args.project_root.resolve()
    map_dir = root / 'experiment/task/thinkahead_maps/exp_maps/original_naming'
    out_dir = args.output_dir or (root / 'results/mechanism_simulations')
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(map_dir)
    numeric_target = empirical_numeric_trial_target(root)

    rows = []
    master = np.random.SeedSequence(args.seed)
    grid = parameter_grid()
    total_configs = sum(len(v) for v in grid.values())
    child_seeds = iter(master.spawn(total_configs * len(tasks) * args.repetitions))

    for family, plist in grid.items():
        for pid, p in enumerate(plist):
            pjson = json.dumps(asdict(p), sort_keys=True)
            for task in tasks:
                for rep in range(args.repetitions):
                    rng = np.random.default_rng(next(child_seeds))
                    result = simulate(task, p, rng)
                    rows.append({
                        'family': family,
                        'parameter_id': pid,
                        'trial_id': task.trial_id,
                        'repetition': rep,
                        'params': pjson,
                        **result,
                    })

    runs = pd.DataFrame(rows)
    summary = summarize(runs, numeric_target)
    ranking = rank_models(summary)
    best = ranking.sort_values('joint_loss').groupby('family', as_index=False).first().sort_values('joint_loss')
    best['family_rank'] = np.arange(1, len(best)+1)

    runs.to_csv(out_dir / 'all_runs.csv', index=False)
    summary.to_csv(out_dir / 'all_parameter_summary.csv', index=False)
    ranking.to_csv(out_dir / 'all_parameter_ranking.csv', index=False)
    best.to_csv(out_dir / 'best_by_family.csv', index=False)
    (out_dir / 'README.txt').write_text(
        'Symbolic planner mechanism simulations on all 90 original ThinkAhead graphs.\n'
        'No LLM/API calls are made. Ranking is an exploratory aggregate fit to the GPT-4.1 CoT Names targets.\n'
        'The median-first-error-depth proxy is path-valid-prefix length, not the paper\'s exact mistake-lookahead statistic.\n'
    )
    print(best[['family_rank','family','joint_loss','reward_mean','reward_completed_mean','success_rate','no_path_rate','invalid_path_rate','rho_vs_numeric_empirical','median_first_error_depth','params']].to_string(index=False))

if __name__ == '__main__':
    main()
