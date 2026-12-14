from __future__ import annotations
import json, math, heapq, itertools, glob, ast
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Set
import numpy as np, pandas as pd, networkx as nx
from sklearn.model_selection import RepeatedKFold
from scipy.stats import spearmanr

PACKAGE_ROOT = Path(__file__).resolve().parents[4]
ROOT = PACKAGE_ROOT / 'core_benchmark'
OUT = PACKAGE_ROOT / '_reproduced_m6'
OUT.mkdir(parents=True, exist_ok=True)
MAPDIR=ROOT/'experiment/task/thinkahead_maps/exp_maps/original_naming'
NAME_MAP={int(k):v for k,v in json.loads((ROOT/'experiment/task/thinkahead_maps/node_id_to_name_mapping.json').read_text()).items()}

@dataclass
class Task:
    trial_id:str; graph:nx.Graph; start:int; rewards:Set[int]

def load_tasks():
    out=[]
    for path in sorted(MAPDIR.glob('*.json')):
        r=json.loads(path.read_text()); g=nx.Graph(); g.add_nodes_from(int(n['ID']) for n in r['nodes']); g.add_edges_from((int(e['SOURCE']),int(e['TARGET'])) for e in r['links'])
        out.append(Task(path.stem,g,int(r['start']),{int(n['ID']) for n in r['nodes'] if int(n.get('reward',0))==1}))
    return out

def levsim(a,b):
    a=a.lower(); b=b.lower();
    # normalized Levenshtein
    dp=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        nd=[i]
        for j,cb in enumerate(b,1): nd.append(min(nd[-1]+1,dp[j]+1,dp[j-1]+(ca!=cb)))
        dp=nd
    return 1-dp[-1]/max(1,len(a),len(b))
SIM={(i,j):levsim(NAME_MAP.get(i,str(i)),NAME_MAP.get(j,str(j))) for i in NAME_MAP for j in NAME_MAP}

def validate(task,path):
    if not path:return [],0,'empty'
    valid=[path[0]]; seen={path[0]}; err=''
    for n in path[1:]:
        if n in seen: err='node_revisited'; break
        if not task.graph.has_edge(valid[-1],n): err='invalid_connection'; break
        valid.append(n); seen.add(n)
    return valid,len(task.rewards.intersection(valid)),err

def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))

def config_grid():
    cfg=[]
    def add(f,pars):
        for i,p in enumerate(pars): cfg.append((f,i,p))
    add('candidate_generation',[
        dict(base_keep=.85,frontier_pen=.04,degree_pen=.02,min_keep=1),
        dict(base_keep=.72,frontier_pen=.06,degree_pen=.03,min_keep=1),
        dict(base_keep=.60,frontier_pen=.08,degree_pen=.04,min_keep=1),
        dict(base_keep=.48,frontier_pen=.10,degree_pen=.05,min_keep=0)])
    add('confidence_abandonment',[
        dict(intercept=-7.0,stale=.28,frontier=.025,ambiguity=.8),
        dict(intercept=-6.2,stale=.35,frontier=.035,ambiguity=1.0),
        dict(intercept=-5.5,stale=.42,frontier=.05,ambiguity=1.2),
        dict(intercept=-4.8,stale=.50,frontier=.07,ambiguity=1.4)])
    add('accumulating_state_drift',[
        dict(base=.002,depth=.0006,persist=.30),dict(base=.004,depth=.0010,persist=.45),dict(base=.007,depth=.0015,persist=.60),dict(base=.012,depth=.0022,persist=.75)])
    add('dynamic_retrieval',[
        dict(base=.025,degree=.012,frontier=.002,retry=.75),dict(base=.045,degree=.018,frontier=.003,retry=.60),dict(base=.070,degree=.024,frontier=.004,retry=.45),dict(base=.100,degree=.030,frontier=.006,retry=.30)])
    add('dynamic_binding',[
        dict(base=.002,frontier=.0005,similarity=.025),dict(base=.004,frontier=.0010,similarity=.045),dict(base=.007,frontier=.0018,similarity=.070),dict(base=.012,frontier=.0028,similarity=.100)])
    add('mixture_failures',[
        dict(clean=.35,candidate=.25,retrieval=.20,abandon=.15,drift=.05,severity=1),
        dict(clean=.20,candidate=.30,retrieval=.25,abandon=.18,drift=.07,severity=2),
        dict(clean=.10,candidate=.32,retrieval=.28,abandon=.20,drift=.10,severity=3),
        dict(clean=.05,candidate=.30,retrieval=.30,abandon=.22,drift=.13,severity=4)])
    return cfg

def simulate(task,fam,p,rng):
    # mixture chooses a component and corresponding severity parameters
    if fam=='mixture_failures':
        comps=['clean','candidate_generation','dynamic_retrieval','confidence_abandonment','accumulating_state_drift']
        w=np.array([p['clean'],p['candidate'],p['retrieval'],p['abandon'],p['drift']],float); w/=w.sum(); fam=rng.choice(comps,p=w)
        sev=p['severity']-1
        maps={
          'candidate_generation':config_grid()[sev][2],
          'confidence_abandonment':config_grid()[4+sev][2],
          'accumulating_state_drift':config_grid()[8+sev][2],
          'dynamic_retrieval':config_grid()[12+sev][2]}
        p=maps.get(fam,{})
    dist=dict(nx.all_pairs_shortest_path_length(task.graph)); tie=itertools.count(); left0=frozenset(r for r in task.rewards if r!=task.start)
    heap=[(0,next(tie),(task.start,),left0,None)]; seen=set(); best=(task.start,); bestleft=left0; expansions=0; maxfront=1; term='frontier_exhausted'; stale=0
    while heap and expansions<80:
        _,_,path,left,drift_node=heapq.heappop(heap); pos=path[-1]; key=(pos,frozenset(path[-20:]),left,drift_node)
        if key in seen: continue
        seen.add(key)
        improved=len(left)<len(bestleft)
        if improved or (len(left)==len(bestleft) and len(path)>len(best)): best,bestleft=path,left; stale=0 if improved else stale+1
        else: stale+=1
        if not left: best,bestleft=path,left; term='success'; break
        expansions+=1
        if fam=='confidence_abandonment':
            # ambiguity = fraction of frontier states tied close to best priority
            amb=min(1.0,len(heap)/max(1,task.graph.number_of_nodes()))
            pr=sigmoid(p['intercept']+p['stale']*stale+p['frontier']*len(heap)+p['ambiguity']*amb)
            if rng.random()<pr: term='confidence_abandon'; break
        source=pos
        next_drift=drift_node
        if fam=='accumulating_state_drift':
            if drift_node is not None and rng.random()<p['persist']: source=drift_node
            elif rng.random()<min(.45,p['base']+p['depth']*len(path)):
                candidates=[n for n in task.graph.nodes if n!=pos]; source=int(rng.choice(candidates)); next_drift=source
            else: next_drift=None
        neigh=list(task.graph.neighbors(source))
        if fam=='dynamic_retrieval':
            om=min(.90,p['base']+p['degree']*max(0,len(neigh)-2)+p['frontier']*len(heap))
            kept=[n for n in neigh if rng.random()>om]
            if not kept and neigh and rng.random()<p['retry']:
                kept=[n for n in neigh if rng.random()>om*.35]
            neigh=kept
        if fam=='candidate_generation' and neigh:
            kp=max(.02,p['base_keep']-p['frontier_pen']*math.log1p(len(heap))-p['degree_pen']*max(0,len(neigh)-2))
            kept=[n for n in neigh if rng.random()<kp]
            if len(kept)<p['min_keep']:
                kept=list(rng.choice(neigh,size=min(p['min_keep'],len(neigh)),replace=False))
            neigh=kept
        if fam=='dynamic_binding' and neigh:
            active=list({x[-3][-1] for x in heap[:30]})+[pos]
            mean_sim=max([SIM.get((pos,a),0) for a in active if a!=pos] or [0])
            pb=min(.55,p['base']+p['frontier']*len(heap)+p['similarity']*mean_sim)
            nn=[]
            for n in neigh:
                if rng.random()<pb:
                    candidates=[x for x in task.graph.nodes if x!=n]
                    weights=np.array([math.exp(4*SIM.get((n,x),0)) for x in candidates]); weights/=weights.sum(); n=int(rng.choice(candidates,p=weights))
                nn.append(n)
            neigh=nn
        for n in neigh:
            n=int(n)
            if n in path: continue
            left2=left-{n}; d=dist.get(n,{}); far=max((d.get(r,999) for r in left2),default=0); score=far
            heapq.heappush(heap,(score,next(tie),path+(n,),left2,next_drift))
        
        if len(heap)>120:
            heap=heapq.nsmallest(120,heap);heapq.heapify(heap)
        maxfront=max(maxfront,len(heap))
    if expansions>=80 and term=='frontier_exhausted':term='expansion_budget'
    valid,col,err=validate(task,best); reward=col/max(1,len(task.rewards)); usable=len(best)>1 and term!='frontier_exhausted'; no=int(not usable or (term in ['frontier_exhausted','expansion_budget'] and col==0))
    if no:reward=0
    success=int(not err and col==len(task.rewards) and term=='success')
    return dict(reward=reward,success=success,no_path=no,invalid_path=int(bool(err)),valid_path_length=len(valid),first_error_depth=len(valid) if err else np.nan,path_length=len(best),terminated_reason=term,error_type=err)

def load_emp():
    frames=[]; base=ROOT/'results'/'gpt-4.1-2025-04-14'/'CoTStrategy'
    def parse(x):
        try:return ast.literal_eval(str(x))
        except:return {}
    for c,n in [('Numeric','random_naming'),('Names','names_naming')]:
        for fp in glob.glob(str(base/n/'sorted_nodes_sorted_edges'/'ids'/'*'/'path_analysis_results.csv')):
            d=pd.read_csv(fp); d['condition']=c; frames.append(d)
    d=pd.concat(frames); d['no_path']=d.invalid_path_format.fillna(False).astype(bool).astype(int); d['success']=d.label.eq('success').astype(int); d['err']=d.error_details.apply(lambda x:(parse(x) or {}).get('type','')); d['invalid_path']=d.err.isin(['invalid_connection','node_revisited']).astype(int); d['reward']=d.percentage_total_rewards_collected_in_valid_segment/100; d['valid_len']=d.valid_path_length
    return d.groupby(['condition','TrialID']).agg(reward=('reward','mean'),success=('success','mean'),no_path=('no_path','mean'),invalid_path=('invalid_path','mean'),valid_len=('valid_len','mean')).reset_index()

def main():
    tasks=load_tasks(); grid=config_grid(); rows=[]; seed=np.random.SeedSequence(20260719); children=iter(seed.spawn(len(tasks)*len(grid)*3))
    for fam,pid,p in grid:
        for t in tasks:
            for rep in range(3):
                r=simulate(t,fam,p,np.random.default_rng(next(children))); rows.append(dict(family=fam,parameter_id=pid,trial_id=t.trial_id,repetition=rep,params=json.dumps(p,sort_keys=True),**r))
    runs=pd.DataFrame(rows); runs.to_csv(OUT/'new_model_runs.csv',index=False)
    agg=runs.groupby(['family','parameter_id','trial_id']).agg(reward=('reward','mean'),success=('success','mean'),no_path=('no_path','mean'),invalid_path=('invalid_path','mean'),valid_len=('valid_path_length','mean')).reset_index(); agg.to_csv(OUT/'new_model_trial_predictions.csv',index=False)
    emp=load_emp(); names=emp[emp.condition=='Names'].set_index('TrialID'); num=emp[emp.condition=='Numeric'].set_index('TrialID')
    trials=sorted(set(names.index)&set(agg.trial_id)); names=names.loc[trials]; num=num.loc[trials]
    metrics=['reward','success','no_path','invalid_path','valid_len']; floors={'reward':.1,'success':.1,'no_path':.05,'invalid_path':.05,'valid_len':2}
    models=agg[['family','parameter_id']].drop_duplicates(); rowscv=[]; sels=[]; rkf=RepeatedKFold(n_splits=5,n_repeats=10,random_state=11); X=np.arange(len(trials))
    for fold,(tri,tei) in enumerate(rkf.split(X)):
        tr=[trials[i] for i in tri]; te=[trials[i] for i in tei]; scales={m:max(names.loc[tr,m].std(),floors[m]) for m in metrics}; cand=[]
        for _,mo in models.iterrows():
            g=agg[(agg.family==mo.family)&(agg.parameter_id==mo.parameter_id)].set_index('trial_id').loc[trials]
            loss=np.mean([np.mean(((g.loc[tr,m]-names.loc[tr,m])/scales[m])**2) for m in metrics]); cand.append((loss,mo.family,int(mo.parameter_id)))
        cand.sort(); _,fam,pid=cand[0]; pred=agg[(agg.family==fam)&(agg.parameter_id==pid)].set_index('trial_id').loc[trials]; sels.append(dict(fold=fold,family=fam,parameter_id=pid,train_loss=cand[0][0]))
        for model in ['selected_new_mechanism','constant_mean','affine_numeric']:
            for m in metrics:
                ytr=names.loc[tr,m].values; yte=names.loc[te,m].values
                if model=='selected_new_mechanism': pp=pred.loc[te,m].values
                elif model=='constant_mean': pp=np.full(len(te),ytr.mean())
                else:
                    xtr=num.loc[tr,m].values; xte=num.loc[te,m].values
                    if np.std(xtr)<1e-9:pp=np.full(len(te),ytr.mean())
                    else:a,b=np.polyfit(xtr,ytr,1);pp=a*xte+b
                mae=np.mean(abs(pp-yte)); denom=np.sum((yte-ytr.mean())**2); r2=1-np.sum((pp-yte)**2)/denom if denom else np.nan; rho=spearmanr(pp,yte).statistic if len(np.unique(pp))>1 and len(np.unique(yte))>1 else np.nan
                rowscv.append(dict(fold=fold,model=model,metric=m,mae=mae,r2=r2,spearman=rho))
    cv=pd.DataFrame(rowscv); sel=pd.DataFrame(sels); cv.to_csv(OUT/'cv_fold_scores.csv',index=False); sel.to_csv(OUT/'selected_models.csv',index=False)
    sm=cv.groupby(['model','metric']).agg(mae=('mae','mean'),r2=('r2','mean'),spearman=('spearman','mean')).reset_index(); sm.to_csv(OUT/'cv_summary.csv',index=False)
    sf=sel.groupby(['family','parameter_id']).size().rename('n').reset_index().sort_values('n',ascending=False);sf['prop']=sf.n/len(sel);sf.to_csv(OUT/'selection_frequency.csv',index=False)
    # aggregate fit ranking
    targ={'reward':names.reward.mean(),'success':names.success.mean(),'no_path':names.no_path.mean(),'invalid_path':names.invalid_path.mean(),'valid_len':names.valid_len.mean()}
    ar=[]
    for _,mo in models.iterrows():
        g=agg[(agg.family==mo.family)&(agg.parameter_id==mo.parameter_id)]; vals={m:g[m].mean() for m in metrics}; loss=np.mean([((vals[m]-targ[m])/floors[m])**2 for m in metrics]); ar.append(dict(family=mo.family,parameter_id=int(mo.parameter_id),aggregate_loss=loss,**vals))
    rank=pd.DataFrame(ar).sort_values('aggregate_loss');rank.to_csv(OUT/'aggregate_ranking.csv',index=False)
    report=['# Dynamic candidate mechanism tests','',f'Tested {len(models)} parameterizations across six new families on {len(tasks)} graphs, 12 stochastic repetitions each.','', '## Held-out results','']
    for m in metrics:
        z=sm[sm.metric==m].set_index('model');report.append(f"- {m}: new mechanism MAE {z.loc['selected_new_mechanism','mae']:.3f}, constant {z.loc['constant_mean','mae']:.3f}, affine Numeric→Names {z.loc['affine_numeric','mae']:.3f}; new mechanism R² {z.loc['selected_new_mechanism','r2']:.3f}.")
    report+=['','## Selection frequency','']+[f"- {r.family} parameter {int(r.parameter_id)}: {100*r.prop:.1f}%" for _,r in sf.head(8).iterrows()]
    report+=['','## Best aggregate fits','']+[f"- {r.family} parameter {int(r.parameter_id)}: loss {r.aggregate_loss:.3f}; reward {r.reward:.3f}, success {r.success:.3f}, no-path {r.no_path:.3f}, invalid {r.invalid_path:.3f}, valid length {r.valid_len:.2f}." for _,r in rank.head(8).iterrows()]
    (OUT/'REPORT.md').write_text('\n'.join(report)); print(sm.to_string(index=False)); print('\nSELECTION\n',sf.head().to_string(index=False)); print('\nAGG\n',rank.head().to_string(index=False))
if __name__=='__main__':main()
