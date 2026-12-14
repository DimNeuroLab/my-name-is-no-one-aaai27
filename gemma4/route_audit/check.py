"""Recompute difficulty correlations and locate every archived 31B witness in raw text."""
import csv, json, re, sys
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
from scipy.stats import spearmanr
base=Path(__file__).resolve().parent
g=base
audit=base/'stages/gemma_outcome_availability_stages_20261101'
graphs={x['graph_id']:x for x in json.loads((base.parents[1]/'controls/shared_order/fixed_neutral_order_1620_historical_prompt/data/graphs.json').read_text())}
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (g/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
human={r['TrialID']:float(r['human_reward_pct']) for r in read(g/'human_by_graph.csv')}
assert set(human)==set(graphs) and len(human)==90
trials=read(g/'trials_long.csv')
cells=defaultdict(dict)
index={}
for r in trials:
    c,n,p,t=r['condition'],r['naming'],int(r['prompt']),r['TrialID']
    assert (c,n,p,t) not in index
    index[c,n,p,t]=r
    cells[c,n][p,t]=float(r['reward_pct'])
assert len(cells)==39 and len(index)==7019
out=[];long=[]
for (c,n),scores in sorted(cells.items()):
    gids=sorted(human)
    means={t:mean(scores[p,t] for p in (0,1) if (p,t) in scores) for t in gids}
    def rho(y):
        return float(spearmanr([human[t] for t in y],list(y.values())).statistic)
    each=[rho({t:scores[p,t] for t in gids if (p,t) in scores}) for p in (0,1)]
    out.append(dict(condition=c,naming=n,graphs=len(gids),attempts=len(scores),rho_of_graph_means=rho(means),
                    rho_prompt0=each[0],rho_prompt1=each[1],mean_of_prompt_rhos=mean(each)))
    for t in gids:long.append(dict(condition=c,naming=n,TrialID=t,human_pct=human[t],p0=scores.get((0,t)),p1=scores.get((1,t)),model_mean_pct=means[t]))
write('difficulty_recomputed.csv',out)
write('difficulty_inputs.csv',long)
print('39 difficulty rows from prompts 0 and 1.')
raw={}
csv.field_size_limit(10000000)
for f in (g/'results').glob('*31b*think*/Predict*/*/sorted*/ids/*/results*.csv'):
    if 'names_naming' in f.parts:continue
    naming='numbers' if 'random_naming' in f.parts else 'names_numbers_order'
    for r in read(f):
        key=(naming,int(f.parent.name),r['trialID'])
        assert key not in raw
        raw[key]=(f.relative_to(g),r)
assert len(raw)==360
witness={x['case_id']:x['path'] for x in json.loads((audit/'WITNESSES.json').read_text())}
checks=[];counts=Counter()
for x in json.loads((audit/'CALLS.json').read_text()):
    if x['condition']!='Gemma 4 31B Thinking' or x['naming']=='names_alphabetical':continue
    n,p,t=x['naming'],x['prompt'],x['graph_id']
    f,r=raw.pop((n,p,t))
    trial=index[x['condition'],n,p,t]
    assert x['finish_reason']==r['finish_reason']==trial['finish_reason']
    assert abs(x['native_reward']-float(trial['reward_pct'])/100)<1e-10
    unusable=x['native_category']=='unusable'
    assert unusable==(trial['no_path']=='True')==(r['finish_reason']=='length')
    route=witness.get(x['case_id'])
    matched=None
    if route:
        assert unusable and x['availability_phase']=='saved_analysis_complete_lower_native'
        graph=graphs[t]
        edges=set(map(frozenset,graph['edges']))
        assert route[0]==graph['start'] and len(route)==len(set(route))
        assert set(graph['rewards'])<=set(route)
        assert all(frozenset(pair) in edges for pair in zip(route,route[1:]))
        labels=[str(graph['labels'][x['label'].lower()][i]) for i in route]
        matched=re.search(r'(?<!\w)'+r'[^\w]+'.join(map(re.escape,labels))+r'(?!\w)',r['thinking'])
        assert matched,x['case_id']
        counts[n,'witness']+=1
    counts[n,'unusable']+=int(unusable)
    checks.append(dict(case_id=x['case_id'],naming=n,prompt=p,TrialID=t,raw_csv=str(f),finish_reason=r['finish_reason'],
        native_category=x['native_category'],verified_witness=bool(route),start_char=matched.start() if matched else None,
        end_char=matched.end() if matched else None,thinking_excerpt=matched.group() if matched else None,canonical_path=route))
assert not raw
for n,expected in [('names_numbers_order',(28,36)),('numbers',(2,12))]:
    pair=counts[n,'witness'],counts[n,'unusable']
    assert pair==expected
    print(n,*pair)
write('audit_31B.csv',checks)

# Rerun the archived phase join and its independent graph validation in a new folder.
sys.path.insert(0,str(audit.parent))
import audit_gemma_outcome_availability_stages as join
import validate_gemma_outcome_availability_stages as validate
join.O=validate.O=base/'recomputed'/'gemma_join'
join.O.mkdir(exist_ok=True,parents=True)
join.main()
validate.main()
for name in ['CALLS.json','WITNESSES.json','SUMMARY.json']:
    assert json.loads((audit/name).read_text())==json.loads((join.O/name).read_text())
print('Archived 7,019-case join and its witness list reproduced.')
