"""Independent signed-weight reconstruction of final Luna comparisons."""
import collections,hashlib,json,random
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parent;O=B/'luna_three_conditions_20261101'
def load(p):return json.loads(p.read_text())
def main():
    summary=load(O/'SUMMARY.json');graphrows=load(O/'GRAPH_ROWS.json');gids=[x['graph_id'] for x in graphrows];assert len(gids)==90 and gids==sorted(gids)
    files={'low':R/'luna_low_ordering_1620_20261031/plan_diagnostics/checkpoint_1618/CALLS.json'}
    for config,folder in [('none_visible','luna_none_visible_1620_20261101'),('none_answer_only','luna_none_answer_only_1620_20261101')]:
        pointer=load(R/folder/'LATEST_ANALYSIS.json');assert pointer['full_collection_complete'];files[config]=Path(pointer['path'])/'CALLS.json'
    cells=collections.defaultdict(list)
    for config,p in files.items():
        for row in load(p):
            if row['policy'].startswith('neutral_'):cells[config,row['graph_id'],row['label']].append(row['reward'])
    definitions={}
    for config in files:definitions[config]={(config,'names'):1/6,(config,'numeric'):-1/6}
    for a,b in [('none_answer_only','none_visible'),('none_answer_only','low'),('none_visible','low')]:
        definitions[a+'_gap_minus_'+b+'_gap']={(a,'names'):1/6,(a,'numeric'):-1/6,(b,'names'):-1/6,(b,'numeric'):1/6}
    for a,b in [('none_visible','none_answer_only'),('low','none_answer_only'),('low','none_visible')]:
        for label in ['names','numeric','balanced_labels']:
            labels=['names','numeric'] if label=='balanced_labels' else [label];scale=1/(6*len(labels))
            definitions[a+'_reward_minus_'+b+'_reward_'+label]={(c,l):(scale if c==a else -scale) for c in [a,b] for l in labels}
    reports=dict(summary['neutral_label_gaps_and_interactions'],**summary['paired_reward_level_differences']);assert set(reports)==set(definitions)
    bounds={}
    for name,weights in definitions.items():
        values=[]
        for gid in gids:
            lo=hi=0
            for (config,label),w in weights.items():
                observed=cells[config,gid,label];assert len(observed)<=6
                base=w*sum(observed);missing=6-len(observed);lo+=base+min(w,0)*missing;hi+=base+max(w,0)*missing
            values.append((lo,hi))
        bounds[name]=values;expected=[100*sum(x[j] for x in values)/90 for j in [0,1]]
        assert max(abs(a-b) for a,b in zip(expected,reports[name]['gap_or_gap_difference_bounds_pp']))<1e-10
        if abs(expected[0]-expected[1])>1e-10:assert reports[name]['point_estimate_pp'] is None
        else:assert abs(reports[name]['point_estimate_pp']-expected[0])<1e-10
    rng=random.Random(202611010280);boot={name:[[],[]] for name in definitions}
    for _ in range(10000):
        sampled=[rng.randrange(90) for j in range(90)]
        for name,v in bounds.items():
            boot[name][0].append(sum(v[i][0] for i in sampled)/90)
            boot[name][1].append(sum(v[i][1] for i in sampled)/90)
    for name,output in reports.items():
        sortedb=[sorted(x) for x in boot[name]]
        expected=[100*sortedb[0][249],100*sortedb[1][9749]];assert max(abs(a-b) for a,b in zip(expected,output['unadjusted95_envelope_pp']))<1e-9
        if output['kind']=='gap_interaction':
            expected=[100*sortedb[0][82],100*sortedb[1][9916]];assert max(abs(a-b) for a,b in zip(expected,output['three_exploratory_interactions_adjusted_envelope_pp']))<1e-9
        if output['kind']=='reward_level_difference':
            expected=[100*sortedb[0][27],100*sortedb[1][9971]];assert max(abs(a-b) for a,b in zip(expected,output['nine_exploratory_reward_contrasts_adjusted_envelope_pp']))<1e-9
    for config,bylabel in summary['neutral_reward_level_bounds_percent'].items():
        for label,reported in bylabel.items():
            observed=sum(sum(cells[config,gid,label]) for gid in gids);missing=540-sum(len(cells[config,gid,label]) for gid in gids)
            assert max(abs(a-b) for a,b in zip([100*observed/540,100*(observed+missing)/540],reported))<1e-10
    out=dict(configurations=3,graphs=90,label_gaps_and_interactions_checked=6,secondary_reward_differences_checked=9,
        all_signed_call_weight_bounds_and_joint_bootstrap_intervals_reproduced=True,missing_rewards_remain_unknown=True,new_API_calls=0,
        scope='Arithmetic validation,not eliminationofhistoricalbatch,prompt,temperatureorbudgetconfounds. Approximateexploratorymultiplicityenvelopes,notnewprimarytests.')
    (O/'VALIDATED.json').write_text(json.dumps(out,indent=2)+'\n');(O/'VALIDATOR_SOURCE_HASHES.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*files.values(),O/'SUMMARY.json']},indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
