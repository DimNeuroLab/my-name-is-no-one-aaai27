"""Rebuild shared-order results, Luna FULL_RESULTS and paired estimates offline."""
import json, csv, sys, collections, hashlib, subprocess, tempfile, os
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
fixed=base/'fixed_neutral_order_1620_historical_prompt'
m=base/'luna_analysis'
sys.path.insert(0,str(fixed))
import experiment as e
dest=base/'recomputed'
dest.mkdir(exist_ok=True)
def load(p): return json.loads(p.read_text())
def rows(p):
    with p.open() as f:
        for line in f: yield json.loads(line)
def answers(d,plan):
    planned={x['call_id']:x for x in rows(plan)}
    assert len(planned)==1620
    for a in rows(d/'answers.jsonl'):
        c=planned.pop(a['call_id'])
        assert all(c[k]==a[k] for k in ('graph_id','label','policy','repeat'))
        if a['text'] is not None:
            assert hashlib.sha256(a['text'].encode()).hexdigest()==a['sha256']
        yield a,c
    assert not planned

shared=base/'ordering_live_20261027'
with tempfile.TemporaryDirectory() as temp:
    for a,c in answers(shared,fixed/'plan/manifest.jsonl'):
        p=Path(temp)/'calls'/a['call_id']
        p.mkdir(parents=True)
        (p/'output.txt').write_text(a['text'])
        (p/'request.json').write_text(json.dumps(c))
        (p/'result.json').write_text(json.dumps(a['result']))
    subprocess.run([sys.executable,str(fixed/'analyze.py'),'--run',temp,'--out',str(dest/'shared')],check=True)
    for f in ['call_outcomes.csv','condition_summary.csv','SUMMARY.txt']:
        assert (dest/'shared'/f).read_text()==(shared/'analysis'/f).read_text(),f
print('GPT-4.1 original analysis reproduced.')
L=m/'luna_three_conditions_20261101'
source=load(L/'FULL_RESULTS_SOURCE_HASHES.json')
for f,h in source.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
reports=[]
for arm,folder in [('private_low','luna_low_ordering_1620_20261031'),('visible_cot','luna_none_visible_1620_20261101'),('no_cot','luna_none_answer_only_1620_20261101')]:
    d=base/folder
    graphs={g['graph_id']:g for g in load(d/'graphs.json')}
    checkpoint={r['call_id']:r for r in load(next(Path(k) for k in source if k.startswith(folder)))}
    data=[]
    for a,c in answers(d,d/'manifest.jsonl'):
        if a['result']['status']!='received':
            assert not a['text'] and a['call_id'] not in checkpoint
            continue
        r=checkpoint.pop(a['call_id'])
        g=graphs[a['graph_id']]
        score=e.score(a['text'],g,a['label'])
        assert abs(score['reward']-r['reward'])<1e-12
        path=e.parse_path(a['text'])[0]
        i=score['first_error_position']
        error=None
        if i is not None:
            labels={str(x) for x in g['labels'][a['label']]}
            val=str(path[i])
            if val not in labels:error='unknown_label'
            elif i==0:error='wrong_start'
            elif val in map(str,path[:i]):error='vertex_revisit'
            else:error='nonedge'
        strict=score['complete_success'] and error is None
        assert strict==r['strict_complete']
        data.append((a['policy'],a['label'],score['reward'],strict,error,not path))
    assert not checkpoint
    print(arm,len(data),'answers',1620-len(data),'missing')
    for order,n in [('neutral_A',270),('neutral_B',270),('pooled_neutral',540),('identifier_sorted',270),('all_orders',810)]:
        for label in ('numeric','names'):
            cell=[v for v in data if v[1]==label and (v[0]==order or order=='all_orders' or (order=='pooled_neutral' and v[0].startswith('neutral_')))]
            k=len(cell); total=sum(v[2] for v in cell); complete=sum(v[3] for v in cell)
            errors=collections.Counter(v[4] for v in cell if v[4])
            reports.append(dict(condition=arm,order=order,label=label,planned=n,received=k,missing=n-k,
                reward_received_percent=100*total/k,reward_planned_lower_percent=100*total/n,reward_planned_upper_percent=100*(total+n-k)/n,
                strict_complete=complete,strict_received_percent=100*complete/k,strict_planned_lower_percent=100*complete/n,
                strict_planned_upper_percent=100*(complete+n-k)/n,invalid=sum(errors.values()),unusable=sum(v[5] for v in cell),
                first_error_counts=json.dumps(errors,sort_keys=True)))
expected=load(L/'FULL_RESULTS.json')
assert len(reports)==len(expected)==30
for got,ref in zip(reports,expected):
    for k,v in got.items():
        assert (abs(v-ref[k])<1e-9 if type(v)==float else v==ref[k]),(got['condition'],got['order'],got['label'],k,v,ref[k])
with (dest/'FULL_RESULTS.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(reports[0]),delimiter='\t')
    w.writeheader();w.writerows(reports)
(dest/'FULL_RESULTS.json').write_text(json.dumps(reports,indent=2))
print('All 30 Luna rows reproduced from answers.')
sys.path.insert(0,str(m))
import compare_luna_three_conditions as paired
import validate_luna_three_conditions as validate
paired.O=validate.O=dest/'paired'
paired.main()
validate.main()
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-9,(a,b)
    else:assert a==b,(a,b)
compare(load(paired.O/'SUMMARY.json'),load(L/'SUMMARY.json'))
print('Paired estimates and intervals verified.')
