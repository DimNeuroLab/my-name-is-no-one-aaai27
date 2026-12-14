"""All-case phase reconciliation and independent positive-witness graph checks."""
import collections,hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;O=B/'gemma_outcome_availability_stages_20261101'
def main():
 rows=json.loads((O/'CALLS.json').read_text());witnesses=json.loads((O/'WITNESSES.json').read_text());native={r['case_id']:r for r in json.loads((B/'gemma_all_returned_outcomes_20261101/CALLS.json').read_text())};pre={r['case_id']:r for r in json.loads((B/'union_written_solution_readout_20261031/CALLS.json').read_text()) if r['dataset']=='Gemma'};answer={r['case_id']:r for r in json.loads((B/'gemma_answer_blocks_20261101/CALLS.json').read_text())};post={r['case_id']:r for r in json.loads((B/'gemma_post_answer_narrative_20261101/CALLS.json').read_text())};graphs={g['graph_id']:g for g in json.loads((B/'full_state_copy_topology_20261031/GRAPH_SNAPSHOTS.json').read_text())};blocks={(r['case_id'],r['block_index']):r for r in json.loads((B/'gemma_answer_blocks_20261101/BLOCKS.json').read_text())}
 assert len(rows)==7019 and {r['case_id'] for r in rows}==set(native)
 bycase={r['case_id']:r for r in rows};assert len(witnesses)==244 and len({w['case_id'] for w in witnesses})==244
 for r in rows:
  case=r['case_id'];n=native[case];assert (r['native_category'],r['native_reward'])==(n['category'],n['reward'])
  flags=[pre[case]['written_complete_but_lower_native_reward'],answer[case]['new_answer_field_complete_lower_native'],post[case]['new_complete_post_answer_prose_case']]
  assert sum(flags)<=1 and r['verified_complete_but_lower_native']==any(flags)
  assert r['external_last_parseable_reward']==answer[case]['repeated_field_last_parseable_reward']
  assert abs(r['external_last_parseable_reward_gain']-(r['external_last_parseable_reward']-n['reward']))<1e-12
  if flags[0]:assert r['availability_phase']=='saved_analysis_complete_lower_native'
  if flags[1]:assert r['availability_phase']=='later_designated_field_complete_lower_native'
  if flags[2]:assert r['availability_phase']=='only_post_answer_prose_complete_lower_native'
 for w in witnesses:
  case=w['case_id'];r=bycase[case];g=graphs[r['graph_id']];edges={frozenset(e) for e in g['edges']};p=w['path']
  assert r['native_reward']<1 and p[0]==g['start'] and len(p)==len(set(p)) and set(g['rewards'])<=set(p)
  assert all(frozenset(e) in edges for e in zip(p,p[1:]))
  if w['origin']=='existing_pre_answer_or_thinking_union':assert p==pre[case]['chosen_path']
  elif w['origin']=='later_designated_field':
   b=blocks[case,w['detail']['block_index']];assert p==b['physical'] and b['block_index']>0 and b['marker_start']>blocks[case,0]['marker_start']
  else:assert case==2136 and w['origin']=='post_answer_prose'
 assert collections.Counter(r['native_category'] for r in rows if r['verified_complete_but_lower_native'])=={'unusable':99,'nonedge':35,'revisit':99,'legal_incomplete':11}
 assert sum(r['availability_phase']=='saved_analysis_complete_lower_native' for r in rows)==87
 assert sum(r['availability_phase']=='later_designated_field_complete_lower_native' for r in rows)==156
 assert sum(r['native_category']=='unusable' and r['availability_phase']=='saved_analysis_complete_lower_native' for r in rows)==84
 assert sum(r['external_last_parseable_reward_gain']>1e-12 for r in rows)==172 and sum(r['external_last_parseable_reward_gain']< -1e-12 for r in rows)==5
 for naming,total,available in [('numbers',12,2),('names_numbers_order',36,28)]:
  selected=[r for r in rows if r['condition']=='Gemma 4 31B Thinking' and r['naming']==naming and r['native_category']=='unusable']
  assert len(selected)==total and sum(r['availability_phase']=='saved_analysis_complete_lower_native' for r in selected)==available
 for p,h in json.loads((O/'SOURCE_HASHES.json').read_text()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
 result=dict(status='PASS_7019_PHASE_JOINS_244_INDEPENDENT_LEGAL_COMPLETION_WITNESSES_99_OF217_REVISIT_CASES_LATER_FIELDS',temporal_window_definitions_inherited=True,new_model_calls=0)
 (O/'VALIDATED.json').write_text(json.dumps(result,indent=2)+'\n');(O/'VALIDATOR_SOURCE_HASHES.json').write_text(json.dumps({str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
