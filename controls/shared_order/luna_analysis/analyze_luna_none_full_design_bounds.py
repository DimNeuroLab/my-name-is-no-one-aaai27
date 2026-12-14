"""Final-only all-planned label/order contrasts, retaining rejected calls as unknown."""
import collections,hashlib,json,random
from pathlib import Path
B=Path(__file__).resolve().parent;O=B.parent/'luna_none_visible_1620_20261101'
def load(p):return json.loads(p.read_text())
def main():
    assert load(O/'RUN_FINISHED.json')['phase']=='finished'
    pointer=load(O/'LATEST_ANALYSIS.json');assert pointer['full_collection_complete']
    folder=Path(pointer['path']);rows=load(folder/'CALLS.json');primary=load(folder/'SUMMARY.json')
    gids=sorted(g['graph_id'] for g in load(O/'graphs.json'));assert len(gids)==90
    cell=collections.defaultdict(list)
    for r in rows:
        cell[r['graph_id'],r['policy'],r['label']].append(r['reward'])
        if r['policy'].startswith('neutral_'):cell[r['graph_id'],'pooled_neutral',r['label']].append(r['reward'])
    metrics={};missing={}
    for policy,reps in [('neutral_A',3),('neutral_B',3),('identifier_sorted',3),('pooled_neutral',6)]:
        bounds=[];nmissing=collections.Counter()
        for gid in gids:
            names=cell[gid,policy,'names'];numeric=cell[gid,policy,'numeric']
            assert len(names)<=reps and len(numeric)<=reps
            base=(sum(names)-sum(numeric))/reps
            bounds.append((base-(reps-len(numeric))/reps,base+(reps-len(names))/reps))
            nmissing['names']+=reps-len(names);nmissing['numeric']+=reps-len(numeric)
        metrics[policy]=bounds;missing[policy]=dict(nmissing)
    metrics['sorted_minus_pooled_neutral']=[(s[0]-n[1],s[1]-n[0]) for s,n in zip(metrics['identifier_sorted'],metrics['pooled_neutral'])]
    boot={name:[[],[]] for name in metrics};rng=random.Random(2026110102)
    for _ in range(10000):
        draw=[rng.randrange(90) for _ in range(90)]
        for name,bounds in metrics.items():
            for j in (0,1):boot[name][j].append(sum(bounds[i][j] for i in draw)/90)
    contrasts={}
    for name,bounds in metrics.items():
        low=100*sum(b[0] for b in bounds)/90;high=100*sum(b[1] for b in bounds)/90
        envelope=[100*sorted(boot[name][0])[249],100*sorted(boot[name][1])[9749]]
        contrasts[name]=dict(all_planned_gap_bounds_pp=[low,high],graph_bootstrap_bound_envelope95_pp=envelope,
            point_estimate_pp=(low+high)/2 if abs(high-low)<1e-10 else None,missing=missing.get(name),graphs=90)
    if 'neutral_all_planned_gap_bounds_pp' in primary:
        assert all(abs(a-b)<1e-10 for a,b in zip(contrasts['pooled_neutral']['all_planned_gap_bounds_pp'],primary['neutral_all_planned_gap_bounds_pp']))
        assert all(abs(a-b)<1e-10 for a,b in zip(contrasts['pooled_neutral']['graph_bootstrap_bound_envelope95_pp'],primary['neutral_graph_bootstrap_bound_envelope_95_pp']))
    result=dict(received=len(rows),planned=1620,contrasts=contrasts,bootstrap=dict(seed=2026110102,resamples=10000,unit='paired whole graph',percentile_indices=[249,9749]),new_API_calls=0,
        interpretation='Missing calls retain hypothetical reward in [0,1]. Report finite-cohort identification bounds and a graph-bootstrap confidence envelope, not a fabricated point estimate. API rejection is not scored as a planning failure. Sorted-minus-neutral uses simultaneous paired graph draws; no fraction-of-penalty or mediation claim.',
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),folder/'CALLS.json',folder/'SUMMARY.json',O/'graphs.json',O/'manifest.jsonl']})
    (O/'FINAL_FULL_DESIGN_BOUNDS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(contrasts,indent=2))
if __name__=='__main__':main()
