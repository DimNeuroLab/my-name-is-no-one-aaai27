"""Join existing verified availability windows to all reconciled native outcomes."""
import collections,csv,hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;O=B/'gemma_outcome_availability_stages_20261101'
def main():
 O.mkdir(exist_ok=True)
 np=B/'gemma_all_returned_outcomes_20261101/CALLS.json';pp=B/'union_written_solution_readout_20261031/CALLS.json';ap=B/'gemma_answer_blocks_20261101/CALLS.json';bp=B/'gemma_answer_blocks_20261101/BLOCKS.json';zp=B/'gemma_post_answer_narrative_20261101/CALLS.json';wp=B/'gemma_post_answer_narrative_20261101/ADDITIONAL_COMPLETE_PROSE_WITNESSES.json'
 native=json.loads(np.read_text());pre={r['case_id']:r for r in json.loads(pp.read_text()) if r['dataset']=='Gemma'};answers={r['case_id']:r for r in json.loads(ap.read_text())};post={r['case_id']:r for r in json.loads(zp.read_text())};blocks=collections.defaultdict(list)
 for r in json.loads(bp.read_text()):blocks[r['case_id']].append(r)
 extra={r['case_id']:r for r in json.loads(wp.read_text())};rows=[];witnesses=[]
 for n in native:
  case=n['case_id'];p=pre[case];a=answers[case];z=post[case]
  assert n['reward']==p['native_reward']==a['native_reward']==z['native_reward']
  early=bool(p['written_complete_but_lower_native_reward']);later=bool(a['new_answer_field_complete_lower_native']);lateprose=bool(z['new_complete_post_answer_prose_case'])
  assert sum([early,later,lateprose])<=1
  if early:
   phase='saved_analysis_complete_lower_native';witness=p['chosen_path'];origin='existing_pre_answer_or_thinking_union';detail=dict(source_id=p['chosen_source_id'],chosen_origin=p['chosen_origin'])
  elif later:
   phase='later_designated_field_complete_lower_native';good=[b for b in blocks[case] if b['block_index']>0 and b['strict_complete']];assert good and a['first_field_matches_saved_path'] is True
   chosen=min(good,key=lambda b:b['block_index']);witness=chosen['physical'];origin='later_designated_field';detail=dict(block_index=chosen['block_index'],marker_start=chosen['marker_start'])
  elif lateprose:
   phase='only_post_answer_prose_complete_lower_native';witness=extra[case]['path'];origin='post_answer_prose';detail=dict(event_index=extra[case]['event_index'])
  elif n['reward']==1:phase='native_strict_full' if n['category']=='strict_full' else 'native_full_reward_invalid_suffix';witness=None
  else:phase='below_full_without_detected_complete_witness';witness=None
  if witness is not None:witnesses.append(dict(case_id=case,phase=phase,path=witness,origin=origin,detail=detail))
  alt=a['repeated_field_last_parseable_reward'];gain=alt-n['reward']
  rows.append(dict(case_id=case,condition=n['condition'],naming=n['naming'],label=n['label'],graph_id=n['graph_id'],prompt=n['prompt'],native_category=n['category'],native_reward=n['reward'],finish_reason=n['finish_reason'],availability_phase=phase,verified_complete_but_lower_native=witness is not None,external_last_parseable_reward=alt,external_last_parseable_reward_gain=gain))
 table=[]
 for phase,category in sorted({(r['availability_phase'],r['native_category']) for r in rows}):
  subset=[r for r in rows if (r['availability_phase'],r['native_category'])==(phase,category)]
  table.append(dict(availability_phase=phase,native_category=category,responses=len(subset),by_naming=dict(collections.Counter(r['naming'] for r in subset))))
 cells=[]
 for condition,naming in sorted({(r['condition'],r['naming']) for r in rows}):
  subset=[r for r in rows if (r['condition'],r['naming'])==(condition,naming)];unusable=[r for r in subset if r['native_category']=='unusable']
  cells.append(dict(condition=condition,naming=naming,responses=len(subset),native_unusable=len(unusable),unusable_with_saved_analysis_full_witness=sum(r['availability_phase']=='saved_analysis_complete_lower_native' for r in unusable),unusable_with_only_later_field_full_witness=sum(r['availability_phase']=='later_designated_field_complete_lower_native' for r in unusable),unusable_without_detected_full_witness=sum(not r['verified_complete_but_lower_native'] for r in unusable),availability_phase_counts=dict(collections.Counter(r['availability_phase'] for r in subset))))
 summary=dict(responses=len(rows),phase_counts=dict(collections.Counter(r['availability_phase'] for r in rows)),verified_complete_but_lower_native=len(witnesses),availability_by_native_category=dict(collections.Counter(r['native_category'] for r in rows if r['verified_complete_but_lower_native'])),unusable_with_saved_analysis_witness=sum(r['native_category']=='unusable' and r['availability_phase']=='saved_analysis_complete_lower_native' for r in rows),unusable_with_any_audited_witness=sum(r['native_category']=='unusable' and r['verified_complete_but_lower_native'] for r in rows),external_last_parseable_improves=sum(r['external_last_parseable_reward_gain']>1e-12 for r in rows),external_last_parseable_worsens=sum(r['external_last_parseable_reward_gain']< -1e-12 for r in rows),new_model_calls=0,scope='New join of existing witness cohorts and canonical native categories;not new recoveries or native performance improvements. No detected witness does not prove absent solution.')
 for name,obj in [('CALLS.json',rows),('WITNESSES.json',witnesses),('PHASE_OUTCOME_TABLE.json',table),('CONFIGURATION_CELLS.json',cells),('SUMMARY.json',summary)]: (O/name).write_text(json.dumps(obj,indent=2)+'\n')
 with (O/'TABLE.tsv').open('w') as f:
  fields=['availability_phase','native_category','responses'];writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t',extrasaction='ignore');writer.writeheader();writer.writerows(table)
 (O/'SOURCE_HASHES.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [np,pp,ap,bp,zp,wp,Path(__file__)]},indent=2)+'\n');print(json.dumps(summary,indent=2))
 for r in cells:
  if r['condition']=='Gemma 4 31B Thinking' and r['naming'] in ['numbers','names_numbers_order']:print(json.dumps(r))
if __name__=='__main__':main()
