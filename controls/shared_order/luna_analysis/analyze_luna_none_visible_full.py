"""Offline full-cohort Luna-none outcome/visible-trace statistics; optional watcher."""
import argparse,ast,collections,csv,fcntl,hashlib,json,random,re,statistics,time
from pathlib import Path
from types import SimpleNamespace
from frozen_visible_parser_stdlib import parse,Graph
B=Path(__file__).resolve().parent
O=B.parent/'luna_none_visible_1620_20261101'
def load(p):return json.loads(p.read_text())
def grouped(rows,keys):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    return [(dict(zip(keys,k)),v) for k,v in sorted(d.items())]
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def analyze():
    lock=(O/'ANALYSIS.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX)
    manifest=[json.loads(s) for s in (O/'manifest.jsonl').read_text().splitlines()]
    gs={g['graph_id']:g for g in load(O/'graphs.json')};rows=[];events=[];errors=[];ids=set();hashes={}
    for m in manifest:
        p=O/'calls'/m['call_id']
        if not (p/'result.json').exists():continue
        r=load(p/'result.json')
        if r['status']!='received':errors.append(dict(call_id=m['call_id'],policy=m['policy'],label=m['label'],status=r['status'],http_status=r.get('http_status')));continue
        q=load(p/'request.json');assert q==m['request'] and q['reasoning']=={'effort':'none'} and q['temperature']==0.1
        body=load(p/'response.json');assert body['id'] not in ids;ids.add(body['id'])
        text=''.join(c.get('text','') for item in body.get('output',[]) if item.get('type')=='message' for c in item.get('content',[]) if c.get('type')=='output_text')
        assert text==(p/'output.txt').read_text()
        marker=re.search(r'\[\[\s*##\s*solution_path\s*##\s*\]\]',text,re.I)
        reason=text[:marker.start()] if marker else text
        g=gs[m['graph_id']];mapping={str(v):i for i,v in enumerate(g['labels'][m['label']])}
        task=SimpleNamespace(start=g['start'],rewards=set(g['rewards']),graph=Graph(g['nodes'],g['edges']))
        es,ts,counts,_=parse(reason,mapping,task)
        complete=0
        for e in es:
            pp=e['path'];edges={frozenset(x) for x in g['edges']}
            legal=bool(pp) and pp[0]==g['start'] and len(pp)==len(set(pp)) and all(frozenset((a,b)) in edges for a,b in zip(pp,pp[1:]))
            assert legal==e['full_terminal_state_known']
            full=legal and set(g['rewards'])<=set(pp);complete+=full
            events.append(dict(call_id=m['call_id'],**e,all_goals_covered_if_legal=full))
        # Reconstruct the final returned sequence directly from raw text, independently of logged reward.
        physical=[];parse_failure=True
        if marker:
            tail=re.split(r'\[\[\s*##',text[marker.end():],maxsplit=1)[0].strip()
            start=tail.find('[')
            if start>=0:
                try:
                    try:labels=json.JSONDecoder().raw_decode(tail[start:])[0]
                    except ValueError:labels=ast.literal_eval(re.sub(r'\s*```$','',tail[start:]).strip())
                    if isinstance(labels,list) and labels and all(type(v) in (str,int) for v in labels):
                        physical=[mapping.get(str(v),-1) for v in labels];parse_failure=False
                except (ValueError,SyntaxError):pass
        valid=[];error=None;depth=None;edges={frozenset(x) for x in g['edges']}
        for i,v in enumerate(physical):
            if v not in g['nodes']:error='unknown_label'
            elif not valid and v!=g['start']:error='wrong_start'
            elif v in valid:error='vertex_revisit'
            elif valid and frozenset((valid[-1],v)) not in edges:error='nonedge'
            if error:depth=i;break
            valid.append(v)
        reward=len(set(valid)&set(g['rewards']))/len(g['rewards'])
        assert abs(reward-r['reward'])<1e-12,(m['call_id'],reward,r['reward'])
        # Preserve the frozen harness result; never replace it with a reasoning-route recovery.
        native=r['reward'];strict=bool(physical) and not error and set(g['rewards'])<=set(valid)
        finish_reason='stop' if body['status']=='completed' else (body.get('incomplete_details') or {}).get('reason','unknown')
        row=dict(call_id=m['call_id'],graph_id=m['graph_id'],label=m['label'],policy=m['policy'],repeat=m['repeat'],
            reward=native,strict_complete=strict,invalid=bool(error),unusable=parse_failure or not physical,
            native_harness_unusable=r.get('unusable_path'),native_harness_complete=r.get('complete_success'),
            first_constraint_error=error,constraint_error_index=depth,response_status=body['status'],finish_reason=finish_reason,
            designated_answer_markers=len(re.findall(r'\[\[\s*##\s*solution_path\s*##\s*\]\]',text,re.I)),
            private_reasoning_tokens=body['usage']['output_tokens_details']['reasoning_tokens'],
            input_tokens=body['usage']['input_tokens'],output_tokens=body['usage']['output_tokens'],
            visible_reasoning_characters=len(reason),written_complete_candidates=complete,
            written_complete_but_lower_native_reward=bool(complete and native<1),parser_counts=counts)
        rows.append(row)
        hashes[m['call_id']]=dict(request=hashlib.sha256((p/'request.json').read_bytes()).hexdigest(),
            response=hashlib.sha256((p/'response.json').read_bytes()).hexdigest())
    dest=O/'analysis'/('checkpoint_%04d'%len(rows));dest.mkdir(parents=True,exist_ok=True)
    summary=[]
    for k,v in grouped(rows,['policy','label']):
        summary.append(dict(**k,responses=len(v),mean_reward_pct=100*statistics.mean(r['reward'] for r in v),
            strict_complete=sum(r['strict_complete'] for r in v),invalid=sum(r['invalid'] for r in v),unusable=sum(r['unusable'] for r in v),
            token_limit=sum(r['finish_reason']=='max_output_tokens' for r in v),
            private_reasoning_tokens=sum(r['private_reasoning_tokens'] for r in v),
            output_tokens=sum(r['output_tokens'] for r in v),
            visible_reasoning_characters=sum(r['visible_reasoning_characters'] for r in v),
            calls_with_multiple_rooted_candidates=sum(r['parser_counts'].get('rooted_legal_simple_fragments',0)>1 for r in v),
            calls_with_repeated_written_state=sum(r['parser_counts'].get('repeated_full_terminal_states',0)>0 for r in v),
            repeated_written_states=sum(r['parser_counts'].get('repeated_full_terminal_states',0) for r in v),
            complete_written_but_lower_native_reward=sum(r['written_complete_but_lower_native_reward'] for r in v)))
    finished=(O/'RUN_FINISHED.json').exists()
    terminal=finished and load(O/'RUN_FINISHED.json')['phase']=='finished'
    report=dict(planned=1620,received=len(rows),failed=len(errors),attempts_terminal=terminal,
        full_collection_complete=terminal and len(rows)+len(errors)==1620,groups=summary,
        scope='Actual generated visible reasoning and decoded first answer fields. Token-limit status is separate from answer usability and strict path legality; a closed usable answer may precede later truncation. Pre-first-answer route grammar does not cover all later prose. No executed graph environment. No low-vs-none causal effort comparison: prompt and temperature also differ.')
    # Fixed inference schedule: no interim label-effect estimates during collection.
    if report['full_collection_complete']:
        neutral=[r for r in rows if r['policy'].startswith('neutral_')]
        means=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in neutral:means[r['graph_id']][r['label']].append(r['reward'])
        complete_pairs=len(neutral)==1080 and len(means)==90 and all(len(v['names'])==len(v['numeric'])==6 for v in means.values())
        report['neutral_all_planned_responses_received']=complete_pairs
        if complete_pairs:
            diffs=[statistics.mean(v['names'])-statistics.mean(v['numeric']) for v in means.values()]
            rng=random.Random(2026110102)
            bs=sorted(sum(rng.choice(diffs) for _ in diffs)/len(diffs) for _ in range(10000))
            report['neutral_names_minus_numeric_pp']=100*statistics.mean(diffs)
            report['neutral_graph_bootstrap_95_pp']=[100*bs[249],100*bs[9749]]
            report['bootstrap']=dict(unit='whole graph',resamples=10000,seed=2026110102,percentile_indices=[249,9749])
        else:
            report['neutral_inference_status']='Incomplete planned neutral pairs. No zero imputation or automatic retry. Missingness review required.'
            # All-planned estimand: bound missing rewards in [0,1], retaining every planned graph/cell.
            gids=sorted(gs);bounds=[];missing=[]
            for gid in gids:
                v=means[gid];nn=len(v['names']);nz=len(v['numeric'])
                assert nn<=6 and nz<=6
                base=(sum(v['names'])-sum(v['numeric']))/6
                bounds.append((base-(6-nz)/6,base+(6-nn)/6))
                if nn<6 or nz<6:missing.append(dict(graph_id=gid,missing_names=6-nn,missing_numeric=6-nz))
            report['neutral_all_planned_gap_bounds_pp']=[100*statistics.mean(b[j] for b in bounds) for j in (0,1)]
            rng=random.Random(2026110102);boot=[]
            for _ in range(10000):
                sampled=[rng.choice(bounds) for _ in bounds]
                boot.append([statistics.mean(b[j] for b in sampled) for j in (0,1)])
            report['neutral_graph_bootstrap_bound_envelope_95_pp']=[100*sorted(b[0] for b in boot)[249],100*sorted(b[1] for b in boot)[9749]]
            report['neutral_missing_cells']=missing
            report['neutral_bounds_definition']='All90 graphs, six planned responses per label per graph. Missing responses remain unobserved; hypothetical rewards bounded in [0,1]. Lower bound gives missing Names0/Numeric1, upper gives Names1/Numeric0. Bound-envelope graph bootstrap is exploratory, not a point estimate or a claim that rejected prompts earned zero.'
            complete=[v for v in means.values() if len(v['names'])==len(v['numeric'])==6]
            report['complete_graph_sensitivity']=dict(graphs=len(complete),
                gap_pp=100*statistics.mean(statistics.mean(v['names'])-statistics.mean(v['numeric']) for v in complete) if complete else None,
                scope='Excludes entire graphs affected by missingness. Selection may be nonrandom; sensitivity, not substitute primary estimand.')
    dump(dest/'CALLS.json',rows);dump(dest/'VISIBLE_EVENTS.json',events);dump(dest/'ERRORS.json',errors)
    dump(dest/'SOURCE_HASHES.json',hashes);dump(dest/'SUMMARY.json',report)
    dump(O/'LATEST_ANALYSIS.json',dict(path=str(dest),received=len(rows),full_collection_complete=report['full_collection_complete']))
    print(json.dumps(dict(received=len(rows),failed=len(errors),terminal=terminal,path=str(dest))),flush=True)
    return terminal
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    if not args.watch:analyze();return
    previous=-1
    while True:
        n=sum(1 for _ in (O/'calls').glob('*/result.json'))
        finished=(O/'RUN_FINISHED.json').exists()
        if n//270>previous or finished:
            terminal=analyze();previous=n//270
            if finished:break
        time.sleep(20)
if __name__=='__main__':main()
