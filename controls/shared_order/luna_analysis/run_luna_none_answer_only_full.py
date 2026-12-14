"""Prepared instantaneous answer-only third arm;execute only after scope clarified."""
import copy,hashlib,json,random,sys
from pathlib import Path
import run_luna_none_visible_full as transport
B=Path(__file__).resolve().parent;L=B.parent/'luna_low_ordering_1620_20261031';O=B.parent/'luna_none_answer_only_1620_20261101'
FIELD_DECL='1. `reasoning` (str): \n2. `solution_path`'
FIELD_TEMPLATE='[[ ## reasoning ## ]]\n{reasoning}\n\n'
USER_FIELDS='starting with the field `[[ ## reasoning ## ]]`, then `[[ ## solution_path ## ]]`'
INSTRUCTION='Return the solution_path field directly, followed by completed. Do not output a reasoning field, candidate routes, explanations, or checks.'
def prepare():
    source=[json.loads(s) for s in (L/'manifest.jsonl').read_text().splitlines()];assert len(source)==1620;rows=[]
    for s in source:
        q=copy.deepcopy(s['request']);q['reasoning']={'effort':'none'};q['temperature']=.1
        system=q['input'][0]['content'];user=q['input'][1]['content']
        assert system.count(FIELD_DECL)==system.count(FIELD_TEMPLATE)==user.count(USER_FIELDS)==1
        q['input'][0]['content']=system.replace(FIELD_DECL,'1. `solution_path`').replace(FIELD_TEMPLATE,'')+'\n\n'+INSTRUCTION
        q['input'][1]['content']=user.replace(USER_FIELDS,'starting with the field `[[ ## solution_path ## ]]`')
        assert '[[ ## reasoning ## ]]' not in q['input'][0]['content'] and '[[ ## reasoning ## ]]' not in q['input'][1]['content']
        rows.append(dict(call_id=transport.pilot.digest(['luna_none_answer_only_full_v1',s['call_id']])[:24],
            graph_id=s['graph_id'],label=s['label'],policy=s['policy'],repeat=s['repeat'],arm='answer_only_none',
            reference_luna_low_call_id=s['call_id'],original_gpt_call_id=s['source_call_id'],order_sha256=s['order_sha256'],
            request=q,request_sha256=transport.pilot.digest(q)))
    random.Random(202611010280).shuffle(rows)
    O.mkdir(exist_ok=True);manifest=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
    if (O/'manifest.jsonl').exists():assert (O/'manifest.jsonl').read_text()==manifest
    else:
        (O/'manifest.jsonl').write_text(manifest);(O/'graphs.json').write_bytes((L/'graphs.json').read_bytes())
        transport.pilot.write(O/'protocol.json',dict(status='PREPARED_NOT_DISPATCHED_PENDING_RUN_SCOPE_CLARIFICATION',planned_calls=1620,
            model='gpt-6-luna',effort='none',temperature=.1,max_output_tokens=5000,workers=4,retries=0,
            design='90graphs x2labels x3orders x3repeats;exactexistingphysicalgraphs,labelassignments,taskwordingandrow/neighbor/rewardorders.',
            output='Remove reasoning-field declaration/template and start-field instruction from BOTHsystemanduser;request solution_path andcompleted only.',
            input_preservation='Systemtaskobjectiveanduser task/graph bytes unchanged;onlyoutput-format instructionschange. No new solution hints.',
            comparison='Matchednoneeffort/.1temperature/5000capagainstexistingvisibleCoTbatch. Earliercompletedbatchnotcontemporaneouslyrandomized;notpurearchitectureormediationtest.',
            authorization_status='UserrequestedinstantaneousLunabothlabels;whichpendingexperimentisbeingclarifiedbeforeanydispatch.',
            manifest_sha256=transport.pilot.digest(rows),dispatch_seed=202611010280,
            instruction=INSTRUCTION,original_field_declaration=FIELD_DECL,original_field_template=FIELD_TEMPLATE,original_user_field_instruction=USER_FIELDS,
            scoring='Samefrozenparserandvalid-prefixrewardasotherfullruns;answer-onlyadherencemeasuredseparately. Zero private reasoning tokens required by canary and collector.',
            source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),L/'manifest.jsonl',L/'graphs.json',Path(transport.__file__).resolve(),Path(transport.pilot.__file__).resolve()]}))
    assert transport.pilot.digest(rows)==json.loads((O/'protocol.json').read_text())['manifest_sha256']
    return rows
if __name__=='__main__':
    if '--execute' in sys.argv:
        confirmation=O/'RUN_SCOPE_CONFIRMED.json'
        assert confirmation.exists() and json.loads(confirmation.read_text()).get('scope')=='answer_only_1620','Run scope must be confirmed before dispatch.'
    transport.O=O;transport.pilot.O=O;transport.prepare=prepare;transport.main()
