"""Condition-specific graph pairing and deterministic missing-reward bounds."""
import copy
import numpy as np


def summarize(matrix,rng):
    if not len(matrix):return None
    means=matrix.mean(axis=0);boot=matrix[rng.integers(0,len(matrix),(10000,len(matrix)))].mean(axis=1)
    return dict(graphs=len(matrix),numeric_reward=float(means[0]),names_reward=float(means[1]),names_minus_numeric_pp=float(100*(means[1]-means[0])),ci_pp=(100*np.quantile(boot[:,1]-boot[:,0],[.025,.975])).tolist())


def analyze_scores(scores,graph_ids,policies=('neutral_A','neutral_B','identifier_sorted'),labels=('numeric','names')):
    graphs=sorted(graph_ids);assert tuple(labels)==('numeric','names')
    assert tuple(policies)==('neutral_A','neutral_B','identifier_sorted') and all(0<=v<=1 for v in scores.values())
    complete={p:[g for g in graphs if all((g,p,l,r) in scores for l in labels for r in range(3))] for p in policies}
    complete['pooled_neutral']=[g for g in graphs if g in complete['neutral_A'] and g in complete['neutral_B']]
    complete['secondary_common']=[g for g in complete['pooled_neutral'] if g in complete['identifier_sorted']]
    def matrix(gs,ps):
        return np.array([[np.mean([scores[g,p,l,r] for p in ps for r in range(3)]) for l in labels] for g in gs],dtype=float).reshape((-1,2))
    # Anchor each stream to its place in the original complete-design schedule.
    # Missing control graphs must not change primary bootstrap random draws.
    master=np.random.default_rng(20261028);streams={}
    for name in list(policies)+['pooled_neutral','secondary_common']:
        streams[name]=copy.deepcopy(master)
        master.integers(0,len(graphs),(10000,len(graphs)))
    estimates={}
    for p in policies:estimates[p]=summarize(matrix(complete[p],[p]),streams[p])
    estimates['pooled_neutral']=summarize(matrix(complete['pooled_neutral'],['neutral_A','neutral_B']),streams['pooled_neutral'])
    difference=None;common=complete['secondary_common']
    if common:
        a=matrix(common,['identifier_sorted']);b=matrix(common,['neutral_A','neutral_B']);d=(a[:,1]-a[:,0])-(b[:,1]-b[:,0]);boot=d[streams['secondary_common'].integers(0,len(d),(10000,len(d)))].mean(axis=1)
        difference=dict(graphs=len(common),sorted_minus_neutral_gap_pp=float(100*d.mean()),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist())
    def bounds(ps):
        lower=upper=0.;unknown=[]
        for g in graphs:
            intervals={}
            for label in labels:
                keys=[(g,p,label,r) for p in ps for r in range(3)];known=sum(scores[k] for k in keys if k in scores);absent=[k for k in keys if k not in scores];unknown.extend(absent);intervals[label]=(known/len(keys),(known+len(absent))/len(keys))
            lower+=intervals['names'][0]-intervals['numeric'][1];upper+=intervals['names'][1]-intervals['numeric'][0]
        return dict(target_graphs=len(graphs),unknown_responses=len(unknown),unknown_cells=[list(k) for k in unknown],lower_gap_pp=100*lower/len(graphs),upper_gap_pp=100*upper/len(graphs),scope='Deterministic full-design reward bounds using each absent response in [0,1];not imputed estimates or confidence intervals.')
    bounded={p:bounds([p]) for p in policies};bounded['pooled_neutral']=bounds(['neutral_A','neutral_B']);a=bounded['identifier_sorted'];b=bounded['pooled_neutral'];bounded['secondary_difference']=dict(target_graphs=len(graphs),lower_gap_pp=a['lower_gap_pp']-b['upper_gap_pp'],upper_gap_pp=a['upper_gap_pp']-b['lower_gap_pp'],scope='Full-design sorted-minus-neutral gap bounds;not a confidence interval.')
    return dict(estimates=estimates,secondary_difference=difference,complete_graph_ids=complete,full_design_bounds=bounded)
