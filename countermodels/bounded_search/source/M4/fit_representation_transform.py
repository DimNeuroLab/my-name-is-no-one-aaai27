from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_mechanism_simulations import Params, load_tasks, simulate

# Empirical GPT-4.1 CoT random-numeric vs arbitrary-names summaries.
EMP_BEFORE = {
    'reward_mean': 76.27,
    'reward_completed_mean': 76.27,
    'success_rate': 0.36,
    'no_path_rate': 0.0,
}
EMP_AFTER = {
    'reward_mean': 63.82,
    'reward_completed_mean': 71.20,
    'success_rate': 0.24,
    'no_path_rate': 0.111,
    'rho_after_vs_before': 0.428,
}
EMP_DELTA = {
    'reward_mean': EMP_AFTER['reward_mean'] - EMP_BEFORE['reward_mean'],
    'reward_completed_mean': EMP_AFTER['reward_completed_mean'] - EMP_BEFORE['reward_completed_mean'],
    'success_rate': EMP_AFTER['success_rate'] - EMP_BEFORE['success_rate'],
    'no_path_rate': EMP_AFTER['no_path_rate'] - EMP_BEFORE['no_path_rate'],
}

# Scale parameters define practically meaningful mismatch units.
SCALE_AFTER = dict(reward_mean=5.0, reward_completed_mean=5.0,
                   success_rate=.07, no_path_rate=.05, rho_after_vs_before=.10)
SCALE_DELTA = dict(reward_mean=4.0, reward_completed_mean=4.0,
                   success_rate=.06, no_path_rate=.04)
SCALE_BEFORE = dict(reward_mean=5.0, reward_completed_mean=5.0,
                    success_rate=.07, no_path_rate=.03)


def summarize_condition(df: pd.DataFrame) -> dict:
    completed = df[df.no_path == 0]
    return {
        'reward_mean': float(df.reward_pct.mean()),
        'reward_completed_mean': float(completed.reward_pct.mean()) if len(completed) else np.nan,
        'success_rate': float(df.success.mean()),
        'no_path_rate': float(df.no_path.mean()),
        'invalid_path_rate': float(df.invalid_path.mean()),
        'mean_expansions': float(df.expansions.mean()),
    }


def sample_after_params(rng: np.random.Generator) -> Params:
    return Params(
        p_edge_drop=float(rng.choice([0,0,0.01,0.02,0.03,0.04,0.05,0.06])),
        p_false_edge=float(rng.choice([0,0,0.002,0.005,0.01])),
        p_retrieval_omit=float(rng.choice([0,0,0.01,0.02,0.03,0.05,0.07,0.10])),
        p_binding_swap=float(rng.choice([0,0,0.005,0.01,0.015,0.02])),
        visited_cap=int(rng.choice([8,12,16,20,24,32,40,10000], p=[.05,.08,.12,.12,.15,.10,.10,.28])),
        frontier_cap=int(rng.choice([8,16,24,32,64,10000], p=[.03,.06,.08,.10,.10,.63])),
        expansion_cap=int(rng.choice([150,200,300,500], p=[.08,.12,.25,.55])),
        heuristic_noise=float(rng.choice([0,0,0,0.5,1.0,2.0])),
        stop_probability=float(rng.choice([0,0,0,0.0005,0.001,0.002])),
    )


def active_count(p: Params) -> int:
    return int(sum([
        p.p_edge_drop > 0, p.p_false_edge > 0, p.p_retrieval_omit > 0,
        p.p_binding_swap > 0, p.visited_cap < 10000, p.frontier_cap < 10000,
        p.expansion_cap < 500, p.heuristic_noise > 0, p.stop_probability > 0,
    ]))


def objective(before: dict, after: dict, rho: float, p: Params) -> tuple[float, dict]:
    delta = {k: after[k] - before[k] for k in EMP_DELTA}

    before_terms = [((before[k] - EMP_BEFORE[k]) / SCALE_BEFORE[k]) ** 2 for k in EMP_BEFORE]
    after_aug = {**after, 'rho_after_vs_before': rho}
    after_terms = [((after_aug[k] - EMP_AFTER[k]) / SCALE_AFTER[k]) ** 2 for k in EMP_AFTER]
    delta_terms = [((delta[k] - EMP_DELTA[k]) / SCALE_DELTA[k]) ** 2 for k in EMP_DELTA]

    # Primary emphasis is on causal change; after-level fit is secondary; baseline fit is a calibration check.
    loss_delta = float(np.mean(delta_terms))
    loss_after = float(np.mean(after_terms))
    loss_before = float(np.mean(before_terms))
    complexity = 0.02 * active_count(p)
    total = 0.50 * loss_delta + 0.35 * loss_after + 0.15 * loss_before + complexity
    return total, {
        'loss_delta': loss_delta,
        'loss_after': loss_after,
        'loss_before': loss_before,
        'complexity_penalty': complexity,
        **{f'delta_{k}': v for k, v in delta.items()},
    }


def eval_pair(tasks, after_params: Params, reps: int, seed: int, config_id: int):
    before_params = Params(expansion_cap=500)
    rows = []
    # Pair random streams at the trial/repetition level. Before is deterministic, but this makes pairing explicit.
    ss = np.random.SeedSequence([seed, config_id, reps])
    children = iter(ss.spawn(len(tasks) * reps * 2))
    for task in tasks:
        for rep in range(reps):
            b = simulate(task, before_params, np.random.default_rng(next(children)))
            a = simulate(task, after_params, np.random.default_rng(next(children)))
            rows.append({'config_id': config_id, 'condition': 'before_numeric',
                         'trial_id': task.trial_id, 'repetition': rep, **b})
            rows.append({'config_id': config_id, 'condition': 'after_names',
                         'trial_id': task.trial_id, 'repetition': rep, **a})
    df = pd.DataFrame(rows)
    bdf = df[df.condition == 'before_numeric']
    adf = df[df.condition == 'after_names']
    before = summarize_condition(bdf)
    after = summarize_condition(adf)
    bt = bdf.groupby('trial_id').reward_pct.mean()
    at = adf.groupby('trial_id').reward_pct.mean()
    rho = float(spearmanr(bt, at).statistic)
    loss, extras = objective(before, after, rho, after_params)
    summary = {
        'config_id': config_id,
        'loss': loss,
        'rho_after_vs_before': rho,
        'params': json.dumps(asdict(after_params), sort_keys=True),
        **{f'before_{k}': v for k, v in before.items()},
        **{f'after_{k}': v for k, v in after.items()},
        **extras,
    }
    return summary, df


def _worker_eval(args):
    tasks, p, reps, seed, cid = args
    summary, runs = eval_pair(tasks, p, reps, seed, cid)
    return summary, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[4] / 'core_benchmark')
    ap.add_argument('--n-configs', type=int, default=220)
    ap.add_argument('--screen-reps', type=int, default=2)
    ap.add_argument('--top-k', type=int, default=15)
    ap.add_argument('--final-reps', type=int, default=12)
    ap.add_argument('--seed', type=int, default=20260719)
    args = ap.parse_args()

    root = args.project_root.resolve()
    out = root / 'results/mechanism_simulations/representation_transform'
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(root / 'experiment/task/thinkahead_maps/exp_maps/original_naming')

    rng = np.random.default_rng(args.seed)
    anchors = [
        Params(p_retrieval_omit=.07, p_binding_swap=.005, visited_cap=40, expansion_cap=300, stop_probability=.0005),
        Params(p_edge_drop=.03, p_retrieval_omit=.03, visited_cap=24, stop_probability=.001),
        Params(p_edge_drop=.02, p_retrieval_omit=.04, visited_cap=24, expansion_cap=300, stop_probability=.001),
        Params(p_edge_drop=.03, p_false_edge=.002, p_retrieval_omit=.02, p_binding_swap=.005, visited_cap=32),
        Params(p_edge_drop=.02, p_retrieval_omit=.03, p_binding_swap=.005, visited_cap=24, stop_probability=.0005),
    ]
    params = []
    seen = set()
    for p in anchors:
        key = json.dumps(asdict(p), sort_keys=True)
        seen.add(key); params.append(p)
    while len(params) < args.n_configs:
        p = sample_after_params(rng)
        key = json.dumps(asdict(p), sort_keys=True)
        if key not in seen:
            seen.add(key); params.append(p)

    jobs = [(tasks, p, args.screen_reps, args.seed, i) for i, p in enumerate(params)]
    workers = min(8, max(1, mp.cpu_count() - 1))
    with mp.Pool(workers) as pool:
        results = pool.map(_worker_eval, jobs)
    screen = [x[0] for x in results]
    print('screen complete', len(screen), 'best', min(x['loss'] for x in screen), flush=True)
    screen_df = pd.DataFrame(screen).sort_values('loss')
    screen_df.to_csv(out / 'screening.csv', index=False)

    top_rows = list(screen_df.head(args.top_k).reset_index(drop=True).itertuples(index=False))
    final_jobs = [(tasks, Params(**json.loads(row.params)), args.final_reps, args.seed + 100000, int(row.config_id)) for row in top_rows]
    with mp.Pool(workers) as pool:
        final_results = pool.map(_worker_eval, final_jobs)
    finals, final_runs = [], []
    for j, (row, result) in enumerate(zip(top_rows, final_results)):
        s, d = result
        s['screen_loss'] = float(row.loss)
        finals.append(s)
        d['params'] = s['params']
        final_runs.append(d)
        print('final', j + 1, 'cid', int(row.config_id), 'loss', s['loss'], flush=True)

    fdf = pd.DataFrame(finals).sort_values('loss').reset_index(drop=True)
    fdf['rank'] = np.arange(1, len(fdf) + 1)
    fdf.to_csv(out / 'final_ranking.csv', index=False)
    runs = pd.concat(final_runs, ignore_index=True)
    runs.to_csv(out / 'final_runs.csv', index=False)

    best = fdf.iloc[0].to_dict()
    (out / 'best_fit.json').write_text(json.dumps(best, indent=2))

    # Trial-level paired outputs for the winning model.
    best_id = int(fdf.iloc[0].config_id)
    best_runs = runs[runs.config_id == best_id]
    trial = best_runs.groupby(['trial_id', 'condition']).agg(
        reward_pct=('reward_pct', 'mean'), success=('success', 'mean'),
        no_path=('no_path', 'mean'), invalid_path=('invalid_path', 'mean')
    ).reset_index()
    wide = trial.pivot(index='trial_id', columns='condition')
    wide.columns = [f'{metric}_{cond}' for metric, cond in wide.columns]
    wide = wide.reset_index()
    for metric in ['reward_pct', 'success', 'no_path', 'invalid_path']:
        wide[f'delta_{metric}'] = wide[f'{metric}_after_names'] - wide[f'{metric}_before_numeric']
    wide.to_csv(out / 'best_trial_paired.csv', index=False)

    print('\nBEST REPRESENTATION-TRANSFORMATION FIT\n')
    print(fdf.iloc[0].to_string())


if __name__ == '__main__':
    main()
