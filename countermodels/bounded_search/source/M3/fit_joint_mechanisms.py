from __future__ import annotations
import argparse, json, math
from dataclasses import asdict
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

from run_mechanism_simulations import Params, load_tasks, simulate, empirical_numeric_trial_target

TARGET = dict(reward_mean=63.82, reward_completed_mean=71.2, success_rate=.24, no_path_rate=.111, rho=.428)
SCALE = dict(reward_mean=5.0, reward_completed_mean=5.0, success_rate=.07, no_path_rate=.05, rho=.10)

def sample_params(rng):
    # Mixture of sparse and coupled candidates; ranges concentrate on mild corruption.
    d = float(rng.choice([0,0,0.01,0.02,0.03,0.04,0.05,0.06,0.08]))
    fa = float(rng.choice([0,0,0.002,0.005,0.01,0.015]))
    r = float(rng.choice([0,0,0.01,0.02,0.03,0.05,0.07,0.10]))
    b = float(rng.choice([0,0,0.005,0.01,0.015,0.02,0.03]))
    v = int(rng.choice([6,8,10,12,16,24,40,10000], p=[.06,.08,.10,.14,.15,.13,.10,.24]))
    f = int(rng.choice([4,8,12,16,24,32,64,10000], p=[.03,.05,.08,.10,.12,.12,.10,.40]))
    e = int(rng.choice([100,150,200,300,500], p=[.05,.10,.15,.25,.45]))
    h = float(rng.choice([0,0,0,0.5,1.0,2.0]))
    s = float(rng.choice([0,0,0,0.0005,0.001,0.002,0.004]))
    return Params(d,fa,r,b,v,f,e,h,s)

def metrics(df, numeric):
    completed=df[df.no_path==0]
    trial=df.groupby('trial_id').reward_pct.mean()
    common=trial.index.intersection(numeric.index)
    rho=float(spearmanr(trial.loc[common],numeric.loc[common]).statistic) if len(common)>2 else np.nan
    return dict(reward_mean=float(df.reward_pct.mean()),
                reward_completed_mean=float(completed.reward_pct.mean()) if len(completed) else np.nan,
                success_rate=float(df.success.mean()), no_path_rate=float(df.no_path.mean()),
                invalid_path_rate=float(df.invalid_path.mean()), rho=rho,
                mean_expansions=float(df.expansions.mean()))

def loss(m,p):
    vals=[]
    for k in TARGET:
        x=m[k]
        vals.append(9.0 if not np.isfinite(x) else ((x-TARGET[k])/SCALE[k])**2)
    active=sum([p.p_edge_drop>0,p.p_false_edge>0,p.p_retrieval_omit>0,p.p_binding_swap>0,p.visited_cap<10000,p.frontier_cap<10000,p.expansion_cap<500,p.heuristic_noise>0,p.stop_probability>0])
    return float(np.mean(vals)+0.025*active)

def eval_config(tasks,p,reps,seed,numeric,cid):
    ss=np.random.SeedSequence([seed,cid,reps])
    seeds=iter(ss.spawn(len(tasks)*reps)); rows=[]
    for t in tasks:
        for rep in range(reps):
            out=simulate(t,p,np.random.default_rng(next(seeds)))
            rows.append({'config_id':cid,'trial_id':t.trial_id,'repetition':rep,**out})
    df=pd.DataFrame(rows); m=metrics(df,numeric); m['loss']=loss(m,p); m['params']=json.dumps(asdict(p),sort_keys=True); m['config_id']=cid
    return m,df

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[4] / 'core_benchmark'); ap.add_argument('--n-configs',type=int,default=180); ap.add_argument('--screen-reps',type=int,default=2); ap.add_argument('--top-k',type=int,default=15); ap.add_argument('--final-reps',type=int,default=20); ap.add_argument('--seed',type=int,default=71926)
    a=ap.parse_args(); root=a.project_root.resolve(); out=root/'results/mechanism_simulations/joint_fit'; out.mkdir(parents=True,exist_ok=True)
    tasks=load_tasks(root/'experiment/task/thinkahead_maps/exp_maps/original_naming'); numeric=empirical_numeric_trial_target(root)
    rng=np.random.default_rng(a.seed); params=[]; seen=set()
    # Include hand-picked anchors.
    anchors=[
      Params(p_edge_drop=.03,p_false_edge=.005,p_retrieval_omit=.02,p_binding_swap=.005,visited_cap=16,frontier_cap=10000,expansion_cap=500),
      Params(p_edge_drop=.04,p_false_edge=.005,p_retrieval_omit=.03,p_binding_swap=.01,visited_cap=24,frontier_cap=10000,expansion_cap=500),
      Params(p_edge_drop=.03,p_false_edge=.005,p_retrieval_omit=.04,p_binding_swap=.01,visited_cap=12,frontier_cap=32,expansion_cap=500),
      Params(p_edge_drop=.02,p_false_edge=.002,p_retrieval_omit=.03,p_binding_swap=.015,visited_cap=16,frontier_cap=64,expansion_cap=300),
    ]
    for p in anchors: seen.add(json.dumps(asdict(p),sort_keys=True)); params.append(p)
    while len(params)<a.n_configs:
        p=sample_params(rng); key=json.dumps(asdict(p),sort_keys=True)
        if key not in seen: seen.add(key); params.append(p)
    screen=[]
    for i,p in enumerate(params):
        m,_=eval_config(tasks,p,a.screen_reps,a.seed,numeric,i); screen.append(m)
        if (i+1)%20==0: print('screen',i+1,'best',min(x['loss'] for x in screen),flush=True)
    sdf=pd.DataFrame(screen).sort_values('loss'); sdf.to_csv(out/'screening.csv',index=False)
    top=sdf.head(a.top_k)
    finals=[]; allruns=[]
    for j,row in top.reset_index(drop=True).iterrows():
        p=Params(**json.loads(row.params)); cid=int(row.config_id)
        m,d=eval_config(tasks,p,a.final_reps,a.seed+100000,numeric,cid); m['screen_loss']=float(row.loss); finals.append(m); d['params']=m['params']; allruns.append(d)
        print('final',j+1,'cid',cid,'loss',m['loss'],flush=True)
    fdf=pd.DataFrame(finals).sort_values('loss').reset_index(drop=True); fdf['rank']=np.arange(1,len(fdf)+1)
    fdf.to_csv(out/'final_ranking.csv',index=False); pd.concat(allruns,ignore_index=True).to_csv(out/'final_runs.csv',index=False)
    best=fdf.iloc[0]
    (out/'best_fit.json').write_text(json.dumps(best.to_dict(),indent=2))
    print('\nBEST\n',best.to_string())
if __name__=='__main__': main()
