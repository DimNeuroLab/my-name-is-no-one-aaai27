"""Authorized 1620-call Luna-none visible-candidate ordering replication.

Preparation is offline. --execute dispatches at most one request per reserved slot.
No automatic retries, including ambiguous transport failures.
"""
import argparse, collections, concurrent.futures, copy, fcntl, hashlib
import importlib.util, json, os, random
from pathlib import Path
import run_luna_none_visible_pilot as pilot

B = Path(__file__).resolve().parent
L = B.parent / 'luna_low_ordering_1620_20261031'
O = B.parent / 'luna_none_visible_1620_20261101'
pilot.O = O

def prepare():
    source = [json.loads(s) for s in (L/'manifest.jsonl').read_text().splitlines()]
    assert len(source) == 1620
    rows = []
    for s in source:
        q = copy.deepcopy(s['request'])
        q['reasoning'] = {'effort':'none'}
        q['temperature'] = 0.1
        q['input'][-1]['content'] += '\n\n' + pilot.INSTRUCTION
        rows.append(dict(call_id=pilot.digest(['luna_none_visible_full_v1',s['call_id']])[:24],
            graph_id=s['graph_id'], label=s['label'], policy=s['policy'], repeat=s['repeat'],
            arm='visible_candidates_none', reference_luna_low_call_id=s['call_id'],
            original_gpt_call_id=s['source_call_id'], order_sha256=s['order_sha256'],
            request=q, request_sha256=pilot.digest(q)))
    random.Random(2026110101).shuffle(rows)
    assert len({r['call_id'] for r in rows}) == 1620
    for r in rows:
        q=r['request']
        assert q['model']=='gpt-6-luna' and q['reasoning']=={'effort':'none'}
        assert q['temperature']==0.1 and q['max_output_tokens']==5000 and q['store'] is False
        assert not any(k in q for k in ('tools','previous_response_id','conversation'))
    for policy in ('neutral_A','neutral_B'):
        for gid in {r['graph_id'] for r in rows}:
            pair=[r for r in rows if r['policy']==policy and r['graph_id']==gid]
            assert len(pair)==6 and len({r['order_sha256'] for r in pair})==1
    O.mkdir(exist_ok=True)
    data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if (O/'manifest.jsonl').exists():
        assert (O/'manifest.jsonl').read_text()==data
    else:
        (O/'manifest.jsonl').write_text(data)
        (O/'graphs.json').write_bytes((L/'graphs.json').read_bytes())
        pilot.write(O/'protocol.json', dict(planned_calls=1620,graphs=90,
            design='90 graphs x 2 labels x 3 orders x 3 repeats', model='gpt-6-luna',
            effort='none',temperature=0.1,max_output_tokens=5000,
            explicit_instruction=pilot.INSTRUCTION,manifest_sha256=pilot.digest(rows),
            dispatch_seed=2026110101,workers=4,retries=0,
            authorization='User requested full 1620 Luna experiment and reiterated instantaneous-response experiment.',
            distinction='Separate from Luna-low: effort none, temperature 0.1, explicit visible-candidate instruction. Visible text is generated sequentially; not hidden reasoning or executed environment actions.',
            inference='Compare Names/Numeric within each protocol. Across low/none comparison changes effort, temperature and prompt and cannot isolate effort alone.',
            analysis='Full outcomes, graph-paired label contrasts, finish reasons, tokens, visible route/state recurrence, error depth. Parser coverage and selected semantic review reported separately.',
            official_docs=['https://developers.openai.com/api/docs/models/gpt-6-luna','https://developers.openai.com/api/docs/guides/latest-model']))
    assert pilot.digest(rows)==json.loads((O/'protocol.json').read_text())['manifest_sha256']
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');args=ap.parse_args()
    rows=prepare()
    if not args.execute:
        print(json.dumps(dict(status='prepared',planned=len(rows),new_requests=0)));return
    key=os.environ.get('OPENAI_API_KEY');assert key and not os.environ.get('OPENAI_BASE_URL')
    lock=(O/'RUNNING.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending=[r for r in rows if not (O/'calls'/r['call_id']).exists()]
    if not pending:
        print('All slots already attempted; no requests sent.');return
    spec=importlib.util.spec_from_file_location('frozen_score',B.parent/'fixed_neutral_order_1620_historical_prompt/experiment.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    graphs={g['graph_id']:g for g in json.loads((O/'graphs.json').read_text())}
    pilot.write(O/'RUN_STARTED.json',dict(pid=os.getpid(),started=pilot.now(),new_slots=len(pending),workers=4,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    def log(res):
        print(json.dumps(dict(call_id=res['call_id'],status=res['status'],reward=res.get('reward'),
            private_reasoning_tokens=((res.get('usage') or {}).get('output_tokens_details') or {}).get('reasoning_tokens'),
            characters=res.get('output_characters'))),flush=True)
    first=pilot.collect(pending[0],key,graphs,module.score);log(first)
    if first['status']!='received' or ((first.get('usage') or {}).get('output_tokens_details') or {}).get('reasoning_tokens')!=0:
        pilot.write(O/'RUN_FINISHED.json',dict(phase='stopped_after_canary',time=pilot.now(),status=first['status']));return
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        it=iter(pending[1:]);active={};stop=False
        for _ in range(4):
            r=next(it,None)
            if r:active[pool.submit(pilot.collect,r,key,graphs,module.score)]=r['call_id']
        while active:
            done,_=concurrent.futures.wait(active,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                active.pop(f);res=f.result();log(res)
                # Retain known individual prompt rejections, but stop on transport/rate/auth errors.
                stop |= (res['status']!='received' and not (res['status']=='http_error' and res.get('http_status')==400))
                if res['status']=='received':
                    stop |= ((res.get('usage') or {}).get('output_tokens_details') or {}).get('reasoning_tokens')!=0
            if not stop:
                for _ in done:
                    r=next(it,None)
                    if r:active[pool.submit(pilot.collect,r,key,graphs,module.score)]=r['call_id']
    counts=collections.Counter(json.loads(p.read_text())['status'] for p in (O/'calls').glob('*/result.json'))
    pilot.write(O/'RUN_FINISHED.json',dict(phase='stopped_on_error' if stop else 'finished',time=pilot.now(),counts=dict(counts)))
    print(json.dumps(dict(phase='finished',counts=dict(counts))),flush=True)

if __name__=='__main__':main()
