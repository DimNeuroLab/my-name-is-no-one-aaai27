"""Final-only paired graph comparison of Luna-low,none-CoT and none-answer-only."""
import collections,hashlib,json,random
from pathlib import Path
B=Path(__file__).resolve().parent;O=B/'luna_three_conditions_20261101';R=B.parent
def load(p):return json.loads(p.read_text())
def main():
    answer=R/'luna_none_answer_only_1620_20261101'
    assert load(answer/'RUN_FINISHED.json')['phase']=='finished'
    p=load(answer/'LATEST_ANALYSIS.json');assert p['full_collection_complete']
    visible=R/'luna_none_visible_1620_20261101';vp=load(visible/'LATEST_ANALYSIS.json')
    files=dict(low=R/'luna_low_ordering_1620_20261031/plan_diagnostics/checkpoint_1618/CALLS.json',none_visible=Path(vp['path'])/'CALLS.json',none_answer_only=Path(p['path'])/'CALLS.json')
    gids=sorted(g['graph_id'] for g in load(answer/'graphs.json'));assert len(gids)==90;cell=collections.defaultdict(list)
    for config,path in files.items():
        for row in load(path):
            if row['policy'].startswith('neutral_'):cell[config,row['graph_id'],row['label']].append(row['reward'])
    graphrows=[];gaps={name:[] for name in files};level_bounds={name:{label:[] for label in ['names','numeric']} for name in files}
    for gid in gids:
        record=dict(graph_id=gid,configs={})
        for config in files:
            names=cell[config,gid,'names'];numeric=cell[config,gid,'numeric'];assert len(names)<=6 and len(numeric)<=6
            gap=((sum(names)-sum(numeric)-(6-len(numeric)))/6,(sum(names)-sum(numeric)+(6-len(names)))/6);gaps[config].append(gap)
            for label,values in [('names',names),('numeric',numeric)]:level_bounds[config][label].append((sum(values)/6,(sum(values)+6-len(values))/6))
            record['configs'][config]=dict(names=len(names),numeric=len(numeric),gap_bounds=gap,
                reward_bounds={label:level_bounds[config][label][-1] for label in ['names','numeric']})
        graphrows.append(record)
    contrasts={name:v for name,v in gaps.items()};kinds={name:'label_gap' for name in gaps}
    for a,b in [('none_answer_only','none_visible'),('none_answer_only','low'),('none_visible','low')]:
        name=a+'_gap_minus_'+b+'_gap';contrasts[name]=[(u[0]-v[1],u[1]-v[0]) for u,v in zip(gaps[a],gaps[b])];kinds[name]='gap_interaction'
    for a,b in [('none_visible','none_answer_only'),('low','none_answer_only'),('low','none_visible')]:
        for label in ['names','numeric','balanced_labels']:
            def values(config):
                if label!='balanced_labels':return level_bounds[config][label]
                return [tuple((u[j]+v[j])/2 for j in [0,1]) for u,v in zip(level_bounds[config]['names'],level_bounds[config]['numeric'])]
            name=a+'_reward_minus_'+b+'_reward_'+label
            contrasts[name]=[(u[0]-v[1],u[1]-v[0]) for u,v in zip(values(a),values(b))];kinds[name]='reward_level_difference'
    rng=random.Random(202611010280);bs={name:[[],[]] for name in contrasts}
    for _ in range(10000):
        draw=collections.Counter(rng.randrange(90) for _ in range(90))
        for name,values in contrasts.items():
            for j in [0,1]:bs[name][j].append(sum(n*values[i][j] for i,n in draw.items())/90)
    report={}
    for name,values in contrasts.items():
        bound=[100*sum(x[j] for x in values)/90 for j in [0,1]];ordered=[sorted(x) for x in bs[name]]
        report[name]=dict(kind=kinds[name],gap_or_gap_difference_bounds_pp=bound,point_estimate_pp=bound[0] if abs(bound[0]-bound[1])<1e-10 else None,
            unadjusted95_envelope_pp=[100*ordered[0][249],100*ordered[1][9749]])
        if kinds[name]=='gap_interaction':report[name]['three_exploratory_interactions_adjusted_envelope_pp']=[100*ordered[0][82],100*ordered[1][9916]]
        if kinds[name]=='reward_level_difference':report[name]['nine_exploratory_reward_contrasts_adjusted_envelope_pp']=[100*ordered[0][27],100*ordered[1][9971]]
    levels={name:{label:[100*sum(x[j] for x in values)/90 for j in [0,1]] for label,values in labels.items()} for name,labels in level_bounds.items()}
    O.mkdir(exist_ok=True)
    summary=dict(status='FINAL_COMPLETE_ATTEMPTED_DESIGNS',neutral_label_gaps_and_interactions={k:v for k,v in report.items() if v['kind']!='reward_level_difference'},
        paired_reward_level_differences={k:v for k,v in report.items() if v['kind']=='reward_level_difference'},neutral_reward_level_bounds_percent=levels,
        analysis='Pairedwholegraphbootstrap10000draws,seed202611010280;all90graphsretained;missingrewardsbounded0to1,notzeroimputed.',
        multiplicity='Threeexploratorylabel-gapinteractionsandninesecondaryrewardcontrastsareseparateapproximateBonferronipercentilefamilies. Notpreregisteredorexactfinite-sampleinference;canonicalanswer-onlylabelgapisreportedbyitsstandaloneanalysis.',
        scope='None-answer-onlyvsnone-visiblehavesameeffortnone/.1temperature/5000capandphysicaltask/orderdesign,butoutputinstructionsandhistoricalbatchtimediffer. LOWalsochangesprivatereasoning,temperatureconfigurationandbudgetallocation. Noarchitecture/effortalone,mediationoruniversalmodelclaim.',new_API_calls=0)
    for name,data in [('SUMMARY',summary),('GRAPH_ROWS',graphrows),('SOURCE_HASHES',{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),*files.values(),answer/'graphs.json']})]:(O/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
    import validate_luna_three_conditions
    validate_luna_three_conditions.main()
