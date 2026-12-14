"""Offline, graph-paired Luna analysis; never sends model requests."""
import collections,csv,hashlib,importlib.util,json,sys
from pathlib import Path
import joint_repetition_counts
import numpy as np
from run_luna_low_ordering_1620 import O,ORIGINAL,load,digest,write,MODEL
from luna_paired_estimands import analyze_scores

def summarize(matrix,rng):
 if not len(matrix):return None
 means=matrix.mean(axis=0);boot=matrix[rng.integers(0,len(matrix),(10000,len(matrix)))].mean(axis=1);d=boot[:,1]-boot[:,0];return dict(graphs=len(matrix),numeric_reward=float(means[0]),names_reward=float(means[1]),names_minus_numeric_pp=float(100*(means[1]-means[0])),ci_pp=(100*np.quantile(d,[.025,.975])).tolist())
def main():
 plan,protocol=load();graphs={r['graph_id']:r for r in json.loads((O/'graphs.json').read_text())};spec=importlib.util.spec_from_file_location('original_luna_score',ORIGINAL/'experiment.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e);rows=[];missing=[];errors=[];scores={};checks=collections.Counter();response_models=collections.Counter()
 for c in plan:
  folder=O/'calls'/c['call_id'];result=folder/'result.json'
  if not result.exists():missing.append(dict(call_id=c['call_id'],state='reserved_or_running' if folder.exists() else 'not_attempted'));continue
  r=json.loads(result.read_text());assert all(c[k]==r[k] for k in ['call_id','source_call_id','graph_id','policy','label','repeat','request_sha256']);assert json.loads((folder/'request.json').read_text())==c['request'];assert digest(c['request'])==c['request_sha256']
  if r['status']!='received':
   error_code=None;error_file=folder/'error_body.txt'
   if error_file.exists():
    try:error_code=json.loads(error_file.read_text()).get('error',{}).get('code')
    except (ValueError,AttributeError):pass
   errors.append(dict(call_id=c['call_id'],status=r['status'],http_status=r.get('http_status'),error_type=r.get('error_type'),api_error_code=error_code));continue
  body=json.loads((folder/'response.json').read_text());model=body.get('model','');assert model==MODEL or model.startswith(MODEL+'-');assert body.get('reasoning',{}).get('effort')=='low';assert body.get('max_output_tokens')==5000;assert body.get('status') in ['completed','incomplete'];response_models[model]+=1
  text=''.join(part.get('text','') for item in body.get('output',[]) if item.get('type')=='message' for part in item.get('content',[]) if part.get('type')=='output_text');assert text==(folder/'output.txt').read_text();assert hashlib.sha256(text.encode()).hexdigest()==r['output_sha256'];scored=e.score(text,graphs[c['graph_id']],c['label']);assert all(scored[k]==r[k] for k in scored)
  rawpath,parsing=e.parse_path(text);graph=graphs[c['graph_id']];mapping={str(v):i for i,v in enumerate(graph['labels'][c['label']])};path=[mapping.get(str(n)) for n in rawpath] if rawpath else [];valid=[];first=None;kind=None;edges={frozenset(edge) for edge in graph['edges']}
  for i,n in enumerate(path):
   if n is None:kind='unknown_label'
   elif not valid and n!=graph['start']:kind='wrong_start'
   elif n in valid:kind='vertex_revisit'
   elif valid and frozenset((valid[-1],n)) not in edges:kind='nonedge'
   if kind:first=i;break
   valid.append(n)
  reward=len(set(valid)&set(graph['rewards']))/len(graph['rewards']);assert abs(reward-r['reward'])<1e-12 and first==r['first_error_position'];usage=body.get('usage') or {};details=usage.get('output_tokens_details') or {};reasoning=details.get('reasoning_tokens');row={k:c[k] for k in ['call_id','source_call_id','graph_id','policy','label','repeat','order_sha256']};row.update(response_model=model,response_temperature=body.get('temperature'),response_status=body.get('status'),incomplete_reason=(body.get('incomplete_details') or {}).get('reason'),finish_reason=r['finish_reason'],visible_characters=len(text),input_tokens=usage.get('input_tokens'),output_tokens=usage.get('output_tokens'),internal_reasoning_tokens=reasoning,first_constraint_violation_kind=kind,first_constraint_violation_index=first,canonical_returned_path=path,canonical_valid_prefix=valid,**scored);rows.append(row);scores[c['graph_id'],c['policy'],c['label'],c['repeat']]=reward;checks['responses_independently_rescored']+=1
 paired=analyze_scores(scores,graphs,e.POLICIES,e.LABELS);estimates=paired['estimates'];difference=paired['secondary_difference'];cohorts=paired['complete_graph_ids'];complete_graphs=cohorts['secondary_common']
 cell_summary=[]
 for policy in e.POLICIES:
  for label in e.LABELS:
   rr=[r for r in rows if r['policy']==policy and r['label']==label];cell_summary.append(dict(policy=policy,label=label,planned=270,received=len(rr),reward_mean_received=float(np.mean([r['reward'] for r in rr])) if rr else None,unusable=sum(r['unusable_path'] for r in rr),max_token_incomplete=sum(r['incomplete_reason']=='max_output_tokens' for r in rr),constraint_violations=dict(collections.Counter(r['first_constraint_violation_kind'] for r in rr if r['first_constraint_violation_kind']))))
 report=dict(status='final_complete_design' if len(rows)==1620 else 'final_attempted_design_with_request_errors' if not missing else 'provisional_incomplete_design',planned=1620,received=len(rows),missing=len(missing),technical_errors=len(errors),complete_graphs=len(complete_graphs),complete_graph_counts={k:len(v) for k,v in cohorts.items()},complete_graph_ids=cohorts,full_design_bounds=paired['full_design_bounds'],primary_complete=len(cohorts['pooled_neutral'])==len(graphs),primary='pooled_neutral Names minus Numeric reward; graph paired after averaging repeats and neutral orders',estimates=estimates,secondary_difference=difference,cells=cell_summary,response_models=dict(response_models),settings=protocol,analysis_code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('luna_paired_estimands.py')]},bootstrap=dict(seed=20261028,replicates=10000,streams='Independent per-estimand RNG states anchored to the original complete-design schedule;other cohorts cannot change primary draws.'),scope='Primary reward uses only native final field. Technical errors are not counted as planning failures. Internal reasoning token counts are usage metadata,not observed reasoning traces. Incomplete responses with valid final paths retain their earned reward. Each estimand uses its own complete graph cohort; the secondary difference uses their intersection. Request errors remain missing, never reward zero. Full-design bounds are not confidence intervals. Collection remains provisional while slots are pending; no native model improvement is inferred from offline verification.')
 out=O/'analysis';out.mkdir(exist_ok=True)
 write(out/'analysis.json',report);write(out/'call_outcomes.json',rows);write(out/'missing.json',missing);write(out/'technical_errors.json',errors);write(out/'VALIDATED.json',dict(status='PASS_SAVED_REQUESTS_RETURNED_MODEL_EFFORT_BUDGET_VISIBLE_TEXT_AND_INDEPENDENT_GRAPH_RESCORING',checks=dict(checks),final=len(rows)==1620,collection_all_attempted=not missing,primary_complete=len(cohorts['pooled_neutral'])==len(graphs),model_calls=0))
 print(json.dumps(dict(status=report['status'],received=len(rows),missing=len(missing),technical_errors=len(errors),complete_graph_counts={k:len(v) for k,v in cohorts.items()},primary=estimates['pooled_neutral'] if not missing else None),indent=2))
if __name__=='__main__':main()
