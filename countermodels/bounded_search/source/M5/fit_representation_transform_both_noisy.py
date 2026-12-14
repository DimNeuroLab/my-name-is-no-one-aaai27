from __future__ import annotations

import argparse, json, multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_mechanism_simulations import Params, load_tasks, simulate
from fit_representation_transform import (
    EMP_BEFORE, EMP_AFTER, EMP_DELTA, SCALE_BEFORE, SCALE_AFTER, SCALE_DELTA,
    summarize_condition,
)


def active_count(p: Params) -> int:
    return int(sum([
        p.p_edge_drop > 0, p.p_false_edge > 0, p.p_retrieval_omit > 0,
        p.p_binding_swap > 0, p.visited_cap < 10000, p.frontier_cap < 10000,
        p.expansion_cap < 500, p.heuristic_noise > 0, p.stop_probability > 0,
    ]))


def objective(before: dict, after: dict, rho: float, bp: Params, ap: Params):
    delta = {k: after[k] - before[k] for k in EMP_DELTA}
    bterms = [((before[k] - EMP_BEFORE[k]) / SCALE_BEFORE[k]) ** 2 for k in EMP_BEFORE]
    aaug = {**after, 'rho_after_vs_before': rho}
    aterms = [((aaug[k] - EMP_AFTER[k]) / SCALE_AFTER[k]) ** 2 for k in EMP_AFTER]
    dterms = [((delta[k] - EMP_DELTA[k]) / SCALE_DELTA[k]) ** 2 for k in EMP_DELTA]
    lb, la, ld = map(lambda x: float(np.mean(x)), (bterms, aterms, dterms))
    complexity = 0.012 * active_count(bp) + 0.012 * active_count(ap)
    total = .30 * lb + .30 * la + .40 * ld + complexity
    return total, {'loss_before': lb, 'loss_after': la, 'loss_delta': ld,
                   'complexity_penalty': complexity,
                   **{f'delta_{k}': v for k, v in delta.items()}}


def sample_pair(rng: np.random.Generator):
    # Low but nonzero numeric-side impairment.
    bp = Params(
        p_edge_drop=float(rng.choice([0,0,0,.002,.005,.01])),
        p_false_edge=float(rng.choice([0,0,0,.001,.002])),
        p_retrieval_omit=float(rng.choice([0,0,.005,.01,.015,.02])),
        p_binding_swap=float(rng.choice([0,0,0,.002,.005])),
        visited_cap=int(rng.choice([24,32,40,64,10000], p=[.05,.10,.15,.20,.50])),
        frontier_cap=int(rng.choice([32,64,128,10000], p=[.05,.10,.15,.70])),
        expansion_cap=int(rng.choice([300,400,500], p=[.10,.20,.70])),
        heuristic_noise=float(rng.choice([0,0,0,.25,.5,1.0])),
        stop_probability=float(rng.choice([0,0,0,0,.00025,.0005])),
    )
    # Names has the same base impairment plus a nonnegative representation cost.
    ap = Params(
        p_edge_drop=min(.12, bp.p_edge_drop + float(rng.choice([0,0,.005,.01,.02,.03,.04]))),
        p_false_edge=min(.03, bp.p_false_edge + float(rng.choice([0,0,0,.001,.002,.005,.01]))),
        p_retrieval_omit=min(.20, bp.p_retrieval_omit + float(rng.choice([0,.01,.02,.03,.05,.07,.10]))),
        p_binding_swap=min(.08, bp.p_binding_swap + float(rng.choice([0,0,.002,.005,.01,.02]))),
        visited_cap=int(rng.choice([v for v in [8,12,16,20,24,32,40,64,10000] if v <= bp.visited_cap])),
        frontier_cap=int(rng.choice([v for v in [8,16,24,32,64,128,10000] if v <= bp.frontier_cap])),
        expansion_cap=int(rng.choice([v for v in [150,200,300,400,500] if v <= bp.expansion_cap])),
        heuristic_noise=bp.heuristic_noise + float(rng.choice([0,0,0,.25,.5,1.0,2.0])),
        stop_probability=min(.005, bp.stop_probability + float(rng.choice([0,0,0,.00025,.0005,.001,.002]))),
    )
    return bp, ap


def eval_pair(tasks, bp: Params, ap: Params, reps: int, seed: int, cid: int):
    rows=[]
    ss=np.random.SeedSequence([seed,cid,reps])
    children=iter(ss.spawn(len(tasks)*reps*2))
    for task in tasks:
        for rep in range(reps):
            b=simulate(task,bp,np.random.default_rng(next(children)))
            a=simulate(task,ap,np.random.default_rng(next(children)))
            rows.append({'config_id':cid,'condition':'before_numeric','trial_id':task.trial_id,'repetition':rep,**b})
            rows.append({'config_id':cid,'condition':'after_names','trial_id':task.trial_id,'repetition':rep,**a})
    df=pd.DataFrame(rows)
    bdf=df[df.condition=='before_numeric']; adf=df[df.condition=='after_names']
    before=summarize_condition(bdf); after=summarize_condition(adf)
    bt=bdf.groupby('trial_id').reward_pct.mean(); at=adf.groupby('trial_id').reward_pct.mean()
    rho=float(spearmanr(bt,at).statistic)
    loss,extra=objective(before,after,rho,bp,ap)
    summary={'config_id':cid,'loss':loss,'rho_after_vs_before':rho,
             'before_params':json.dumps(asdict(bp),sort_keys=True),
             'after_params':json.dumps(asdict(ap),sort_keys=True),
             **{f'before_{k}':v for k,v in before.items()},
             **{f'after_{k}':v for k,v in after.items()},**extra}
    return summary,df


def worker(x): return eval_pair(*x)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[4] / 'core_benchmark')
    ap.add_argument('--n-configs',type=int,default=260)
    ap.add_argument('--screen-reps',type=int,default=2)
    ap.add_argument('--top-k',type=int,default=16)
    ap.add_argument('--final-reps',type=int,default=12)
    ap.add_argument('--seed',type=int,default=20260720)
    args=ap.parse_args()
    root=args.project_root.resolve(); out=root/'results/mechanism_simulations/representation_transform_both_noisy'; out.mkdir(parents=True,exist_ok=True)
    tasks=load_tasks(root/'experiment/task/thinkahead_maps/exp_maps/original_naming')
    rng=np.random.default_rng(args.seed)
    pairs=[]; seen=set()
    # Include clean-before previous winner as an anchor and plausible noisy baselines.
    anchors=[
      (Params(expansion_cap=500), Params(p_retrieval_omit=.07,p_binding_swap=.005,p_false_edge=.01,visited_cap=32,frontier_cap=64,expansion_cap=500)),
      (Params(p_retrieval_omit=.01,heuristic_noise=.5,expansion_cap=500), Params(p_retrieval_omit=.07,p_binding_swap=.005,visited_cap=32,frontier_cap=64,heuristic_noise=.5,expansion_cap=500)),
      (Params(p_binding_swap=.002,visited_cap=64,expansion_cap=500), Params(p_edge_drop=.02,p_retrieval_omit=.05,p_binding_swap=.007,visited_cap=24,frontier_cap=64,expansion_cap=500)),
    ]
    for pair in anchors:
        key=(json.dumps(asdict(pair[0]),sort_keys=True),json.dumps(asdict(pair[1]),sort_keys=True)); seen.add(key); pairs.append(pair)
    while len(pairs)<args.n_configs:
        pair=sample_pair(rng); key=(json.dumps(asdict(pair[0]),sort_keys=True),json.dumps(asdict(pair[1]),sort_keys=True))
        if key not in seen: seen.add(key); pairs.append(pair)
    jobs=[(tasks,bp,ap,args.screen_reps,args.seed,i) for i,(bp,ap) in enumerate(pairs)]
    workers=min(8,max(1,mp.cpu_count()-1))
    with mp.Pool(workers) as pool: results=pool.map(worker,jobs)
    sdf=pd.DataFrame([r[0] for r in results]).sort_values('loss'); sdf.to_csv(out/'screening.csv',index=False)
    top=sdf.head(args.top_k)
    fjobs=[]
    for row in top.itertuples(index=False):
        fjobs.append((tasks,Params(**json.loads(row.before_params)),Params(**json.loads(row.after_params)),args.final_reps,args.seed+100000,int(row.config_id)))
    with mp.Pool(workers) as pool: fres=pool.map(worker,fjobs)
    finals=[]; runs=[]
    for row,(s,d) in zip(top.itertuples(index=False),fres):
        s['screen_loss']=float(row.loss); finals.append(s); d['before_params']=s['before_params']; d['after_params']=s['after_params']; runs.append(d)
    fdf=pd.DataFrame(finals).sort_values('loss').reset_index(drop=True); fdf['rank']=np.arange(1,len(fdf)+1); fdf.to_csv(out/'final_ranking.csv',index=False)
    rdf=pd.concat(runs,ignore_index=True); rdf.to_csv(out/'final_runs.csv',index=False)
    best=fdf.iloc[0].to_dict(); (out/'best_fit.json').write_text(json.dumps(best,indent=2))
    bid=int(best['config_id']); br=rdf[rdf.config_id==bid]
    trial=br.groupby(['trial_id','condition']).agg(reward_pct=('reward_pct','mean'),success=('success','mean'),no_path=('no_path','mean'),invalid_path=('invalid_path','mean')).reset_index()
    wide=trial.pivot(index='trial_id',columns='condition'); wide.columns=[f'{m}_{c}' for m,c in wide.columns]; wide=wide.reset_index()
    for m in ['reward_pct','success','no_path','invalid_path']: wide[f'delta_{m}']=wide[f'{m}_after_names']-wide[f'{m}_before_numeric']
    wide.to_csv(out/'best_trial_paired.csv',index=False)
    print(fdf.iloc[0].to_string())

if __name__=='__main__': main()
