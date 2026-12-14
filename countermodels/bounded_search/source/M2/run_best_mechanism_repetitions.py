from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from run_mechanism_simulations import Params, load_tasks, simulate, empirical_numeric_trial_target, rank_models

root = Path(__file__).resolve().parents[2]
out = root / 'results/mechanism_simulations'
base = pd.read_csv(out / 'best_by_family.csv')
tasks = load_tasks(root / 'experiment/task/thinkahead_maps/exp_maps/original_naming')
numeric = empirical_numeric_trial_target(root)
rows=[]
seedseq=np.random.SeedSequence(20260720)
children=iter(seedseq.spawn(len(base)*len(tasks)*5))
for _, br in base.iterrows():
    p=Params(**json.loads(br['params']))
    for task in tasks:
        for rep in range(5):
            r=simulate(task,p,np.random.default_rng(next(children)))
            rows.append({'family':br['family'],'parameter_id':int(br['parameter_id']),'trial_id':task.trial_id,'repetition':rep,'params':br['params'],**r})
runs=pd.DataFrame(rows)
summary=[]
for (family,pid),g in runs.groupby(['family','parameter_id'],sort=False):
    trial=g.groupby('trial_id').reward_pct.mean()
    common=trial.index.intersection(numeric.index) if numeric is not None else []
    rho=float(spearmanr(trial.loc[common],numeric.loc[common]).statistic) if len(common)>=3 else np.nan
    completed=g[g.no_path==0]
    summary.append({'family':family,'parameter_id':pid,'params':g.params.iloc[0],
      'reward_mean':g.reward_pct.mean(),'reward_completed_mean':completed.reward_pct.mean() if len(completed) else np.nan,
      'success_rate':g.success.mean(),'no_path_rate':g.no_path.mean(),'invalid_path_rate':g.invalid_path.mean(),
      'median_first_error_depth':g.first_error_depth.median(),'mean_expansions':g.expansions.mean(),
      'rho_vs_numeric_empirical':rho})
summary=pd.DataFrame(summary)
ranking=rank_models(summary)
ranking['family_rank']=range(1,len(ranking)+1)
runs.to_csv(out/'best_models_5rep_runs.csv',index=False)
ranking.to_csv(out/'best_models_5rep_ranking.csv',index=False)
print(ranking[['family_rank','family','joint_loss','reward_mean','reward_completed_mean','success_rate','no_path_rate','invalid_path_rate','rho_vs_numeric_empirical','median_first_error_depth']].to_string(index=False))
