from pathlib import Path
import glob, ast, json
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedKFold
from scipy.stats import spearmanr

PACKAGE_ROOT = Path(__file__).resolve().parents[4]
ROOT = PACKAGE_ROOT / 'core_benchmark'
SIM = PACKAGE_ROOT / 'countermodels/bounded_search/results/M2/all_runs.csv'
OUT = PACKAGE_ROOT / '_reproduced_m7'
OUT.mkdir(parents=True, exist_ok=True)

def parse(x, default=None):
    try:return ast.literal_eval(str(x))
    except:return default

def load_emp():
    frames=[]
    base=ROOT/'results'/'gpt-4.1-2025-04-14'/'CoTStrategy'
    for cond,naming in [('Numeric','random_naming'),('Names','names_naming')]:
      for p in glob.glob(str(base/naming/'sorted_nodes_sorted_edges'/'ids'/'*'/'path_analysis_results.csv')):
        d=pd.read_csv(p); d['condition']=cond; frames.append(d)
    d=pd.concat(frames,ignore_index=True)
    d['no_path']=d.invalid_path_format.fillna(False).astype(bool).astype(int)
    d['success']=d.label.eq('success').astype(int)
    d['err']=d.error_details.apply(lambda x:(parse(x,{}) or {}).get('type',''))
    d['invalid_path']=d.err.isin(['invalid_connection','node_revisited']).astype(int)
    d['reward']=d.percentage_total_rewards_collected_in_valid_segment/100
    d['valid_len']=d.valid_path_length
    agg=d.groupby(['condition','TrialID']).agg(reward=('reward','mean'),success=('success','mean'),no_path=('no_path','mean'),invalid_path=('invalid_path','mean'),valid_len=('valid_len','mean')).reset_index()
    return agg

emp=load_emp(); names=emp[emp.condition=='Names'].set_index('TrialID'); numeric=emp[emp.condition=='Numeric'].set_index('TrialID')
sim=pd.read_csv(SIM)
sagg=sim.groupby(['family','parameter_id','trial_id']).agg(reward=('reward','mean'),success=('success','mean'),no_path=('no_path','mean'),invalid_path=('invalid_path','mean'),valid_len=('valid_path_length','mean')).reset_index()
trials=sorted(set(names.index)&set(sagg.trial_id)); names=names.loc[trials]; numeric=numeric.loc[trials]
metrics=['reward','success','no_path','invalid_path','valid_len']
# Normalize by empirical train SD, with floors to avoid domination
floors={'reward':.10,'success':.10,'no_path':.05,'invalid_path':.05,'valid_len':2.0}
models=sagg[['family','parameter_id']].drop_duplicates().reset_index(drop=True)
rkf=RepeatedKFold(n_splits=5,n_repeats=20,random_state=20260719)
rows=[]; selections=[]
X=np.arange(len(trials))
for fold,(tri,tei) in enumerate(rkf.split(X)):
  train_ids=[trials[i] for i in tri]; test_ids=[trials[i] for i in tei]
  scales={m:max(float(names.loc[train_ids,m].std()),floors[m]) for m in metrics}
  cand=[]
  for _,mo in models.iterrows():
    g=sagg[(sagg.family==mo.family)&(sagg.parameter_id==mo.parameter_id)].set_index('trial_id').loc[trials]
    loss=np.mean([np.mean(((g.loc[train_ids,m]-names.loc[train_ids,m])/scales[m])**2) for m in metrics])
    cand.append((loss,mo.family,int(mo.parameter_id)))
  cand.sort(); _,fam,pid=cand[0]
  pred=sagg[(sagg.family==fam)&(sagg.parameter_id==pid)].set_index('trial_id').loc[trials]
  selections.append({'fold':fold,'family':fam,'parameter_id':pid,'train_loss':cand[0][0]})
  # baselines: train mean and affine mapping from numeric to names per metric
  for model_name in ['selected_mechanism','constant_mean','affine_numeric']:
    for m in metrics:
      ytr=names.loc[train_ids,m].values; yte=names.loc[test_ids,m].values
      if model_name=='selected_mechanism': pte=pred.loc[test_ids,m].values
      elif model_name=='constant_mean': pte=np.full(len(test_ids),ytr.mean())
      else:
        xtr=numeric.loc[train_ids,m].values; xte=numeric.loc[test_ids,m].values
        if np.std(xtr)<1e-9: pte=np.full(len(test_ids),ytr.mean())
        else:
          a,b=np.polyfit(xtr,ytr,1); pte=a*xte+b
      mae=np.mean(np.abs(pte-yte)); rmse=np.sqrt(np.mean((pte-yte)**2))
      denom=np.sum((yte-ytr.mean())**2); r2=1-np.sum((pte-yte)**2)/denom if denom>0 else np.nan
      rho=spearmanr(pte,yte).statistic if len(np.unique(pte))>1 and len(np.unique(yte))>1 else np.nan
      rows.append({'fold':fold,'model':model_name,'metric':m,'mae':mae,'rmse':rmse,'r2':r2,'spearman':rho})

cv=pd.DataFrame(rows); sel=pd.DataFrame(selections)
cv.to_csv(OUT/'fold_level_scores.csv',index=False); sel.to_csv(OUT/'selected_models.csv',index=False)
summary=cv.groupby(['model','metric']).agg(mae_mean=('mae','mean'),mae_sd=('mae','std'),rmse_mean=('rmse','mean'),r2_mean=('r2','mean'),spearman_mean=('spearman','mean')).reset_index()
summary.to_csv(OUT/'cv_summary.csv',index=False)
selfreq=sel.groupby(['family','parameter_id']).size().rename('n_selected').reset_index().sort_values('n_selected',ascending=False); selfreq['proportion']=selfreq.n_selected/len(sel)
selfreq.to_csv(OUT/'selection_frequency.csv',index=False)
# overall aggregate posterior check for most frequent model
best=selfreq.iloc[0]; bp=sagg[(sagg.family==best.family)&(sagg.parameter_id==best.parameter_id)].set_index('trial_id').loc[trials]
check=[]
for m in metrics:
 check.append({'metric':m,'empirical_names_mean':names[m].mean(),'predicted_mean':bp[m].mean(),'empirical_sd_across_trials':names[m].std(),'predicted_sd_across_trials':bp[m].std(),'trial_spearman':spearmanr(names[m],bp[m]).statistic})
pd.DataFrame(check).to_csv(OUT/'posterior_check_most_selected.csv',index=False)
report=['# Held-out graph-level validation of candidate mechanism simulations','',f'Graphs: {len(trials)}; repeated 5-fold CV: 20 repeats ({len(sel)} held-out folds). Candidate selection used training graphs only and a joint normalized loss over reward, success, no-path, invalid-path, and valid-prefix length.','', '## Main result','']
for m in metrics:
 s=summary[summary.metric==m].set_index('model')
 report.append(f"- **{m}**: selected mechanism held-out MAE {s.loc['selected_mechanism','mae_mean']:.3f}, constant baseline {s.loc['constant_mean','mae_mean']:.3f}, affine Numeric→Names baseline {s.loc['affine_numeric','mae_mean']:.3f}; mechanism held-out R² {s.loc['selected_mechanism','r2_mean']:.3f}.")
report += ['', '## Model-selection stability','']
for _,r in selfreq.head(8).iterrows(): report.append(f"- {r.family}, parameter {int(r.parameter_id)}: selected in {100*r.proportion:.1f}% of folds.")
report += ['', '## Interpretation','', 'The precomputed candidate simulations do not show strong graph-level generalization. Aggregate compatibility does not translate into reliable prediction of which individual graphs fail under Names. Model selection is also unstable across folds. This strengthens the constructive-sufficiency claim but argues against treating the fitted parameterization as an identified or validated explanation of GPT behavior.','', 'The affine Numeric→Names baseline is an important comparator: where it equals or outperforms the mechanism model, preserved trial ordering plus a condition-wide degradation is sufficient to explain the held-out data without a detailed mechanistic interpretation.']
(OUT/'REPORT.md').write_text('\n'.join(report))
print(summary.to_string(index=False)); print('\nTOP\n',selfreq.head(10).to_string(index=False))
