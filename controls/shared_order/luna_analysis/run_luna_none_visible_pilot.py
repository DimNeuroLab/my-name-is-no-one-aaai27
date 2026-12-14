"""Small authorized Luna-none visible-reasoning feasibility pilot,not a full replication."""
import argparse,collections,concurrent.futures,copy,datetime,fcntl,hashlib,importlib.util,json,os,time,urllib.error,urllib.request
from pathlib import Path
B=Path(__file__).resolve().parent;L=B.parent/'luna_low_ordering_1620_20261031';O=B.parent/'luna_none_visible_pilot_20261031';MODEL='gpt-6-luna';ENDPOINT='https://api.openai.com/v1/responses'
INSTRUCTION='Use the reasoning field to work through candidate routes before selecting solution_path. Show the candidate paths you consider, the legal next-move checks, and the rewards already collected or still missing. Mark hypothetical candidates separately from the final returned path. Do not shorten this field to a retrospective summary.'
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');q.replace(p)
def prepare():
 if (O/'protocol.json').exists():return
 graphs=json.loads((L/'graphs.json').read_text());gs=[min((g for g in graphs if g['graph_id'].startswith(f)),key=lambda g:g['graph_id']) for f in ['X5Y5','X6Y6','X6Y8']];source=[json.loads(s) for s in (L/'manifest.jsonl').read_text().splitlines()];rows=[]
 for g in gs:
  for label in ['numeric','names']:
   s=next(r for r in source if r['graph_id']==g['graph_id'] and r['policy']=='neutral_A' and r['label']==label and r['repeat']==0)
   for arm in ['original_none','visible_candidates_none']:
    req=copy.deepcopy(s['request']);req['reasoning']={'effort':'none'};req['temperature']=0.1
    if arm=='visible_candidates_none':req['input'][-1]['content']+='\n\n'+INSTRUCTION
    row=dict(call_id=digest(['luna_none_visible_pilot_v1',g['graph_id'],label,arm])[:24],graph_id=g['graph_id'],label=label,policy='neutral_A',repeat=0,arm=arm,reference_luna_low_call_id=s['call_id'],original_gpt_call_id=s['source_call_id'],order_sha256=s['order_sha256'],original_messages_sha256=digest(s['request']['input']),request=req,request_sha256=digest(req));rows.append(row)
 assert len(rows)==12 and len({r['call_id'] for r in rows})==12
 for g in gs:
  for arm in ['original_none','visible_candidates_none']:
   pair=[r for r in rows if r['graph_id']==g['graph_id'] and r['arm']==arm];assert len({r['order_sha256'] for r in pair})==1
 O.mkdir(exist_ok=True);(O/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));write(O/'graphs.json',gs);write(O/'protocol.json',dict(status='prepared_pilot',planned_calls=12,selection='Lexically first graph ID within each of three grid families;not selected using outcomes.',model=MODEL,effort='none',temperature=0.1,max_output_tokens=5000,arms=['original_none','visible_candidates_none'],manifest_sha256=digest(rows),official_docs=['https://developers.openai.com/api/docs/models/gpt-6-luna','https://developers.openai.com/api/docs/guides/latest-model'],explicit_instruction=INSTRUCTION,scope='Pilot of visible-text observability,not label-effect estimate. Original low run had no requested temperature;none0.1 versus low changes settings/budget accounting. No private reasoning disclosure assumed. No expansion to1620calls authorized by this pilot.'))
def collect(r,key,graphs,score):
 p=O/'calls'/r['call_id'];p.parent.mkdir(exist_ok=True)
 try:p.mkdir()
 except FileExistsError:return dict(call_id=r['call_id'],status='already_attempted')
 write(p/'request.json',r['request']);write(p/'STARTED.json',dict(time=now(),pid=os.getpid(),request_sha256=r['request_sha256']));out=dict(call_id=r['call_id'],graph_id=r['graph_id'],label=r['label'],arm=r['arm'],status='transport_error',started=now());t=time.monotonic();text=''
 try:
  q=urllib.request.Request(ENDPOINT,data=json.dumps(r['request'],ensure_ascii=False).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','X-Client-Request-Id':r['call_id']},method='POST')
  with urllib.request.urlopen(q,timeout=300) as response:raw=response.read();write(p/'http_metadata.json',dict(status=response.status,request_id=response.headers.get('x-request-id'),received_at=now()))
  body=json.loads(raw);write(p/'response.json',body);assert body['model']==MODEL or body['model'].startswith(MODEL+'-');text=''.join(c.get('text','') for item in body.get('output',[]) if item.get('type')=='message' for c in item.get('content',[]) if c.get('type')=='output_text');out.update(status='received',response_model=body['model'],response_id=body.get('id'),response_status=body.get('status'),incomplete_details=body.get('incomplete_details'),usage=body.get('usage'),**score(text,graphs[r['graph_id']],r['label']))
 except urllib.error.HTTPError as e:write(p/'HTTP_ERROR.json',dict(status=e.code,body=e.read().decode(errors='replace').replace(key,'[REDACTED]')[:4000]));out.update(status='http_error',http_status=e.code)
 except Exception as e:out.update(status='transport_or_protocol_error',error_type=type(e).__name__,error=str(e).replace(key,'[REDACTED]'))
 (p/'output.txt').write_text(text);out.update(ended=now(),elapsed_seconds=round(time.monotonic()-t,3),output_characters=len(text));write(p/'result.json',out);return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');args=ap.parse_args();prepare();rows=[json.loads(s) for s in (O/'manifest.jsonl').read_text().splitlines()];protocol=json.loads((O/'protocol.json').read_text());assert len(rows)==12 and digest(rows)==protocol['manifest_sha256']
 for r in rows:assert r['request']['model']==MODEL and r['request']['reasoning']=={'effort':'none'} and r['request']['temperature']==0.1 and r['request']['max_output_tokens']==5000 and r['request']['store'] is False and 'tools' not in r['request'] and digest(r['request'])==r['request_sha256']
 if not args.execute:print(json.dumps(dict(status='prepared',planned=12,model_generations=0)));return
 key=os.environ.get('OPENAI_API_KEY');assert key and not os.environ.get('OPENAI_BASE_URL');lock=(O/'RUNNING.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);pending=[r for r in rows if not (O/'calls'/r['call_id']).exists()]
 if not pending:print('No unattempted pilot cells;no requests sent.');return
 spec=importlib.util.spec_from_file_location('frozen_score',B.parent/'fixed_neutral_order_1620_historical_prompt/experiment.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);graphs={g['graph_id']:g for g in json.loads((O/'graphs.json').read_text())};write(O/'RUN_STARTED.json',dict(pid=os.getpid(),started=now(),new_slots=len(pending),workers=2,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 first=collect(pending[0],key,graphs,module.score);print(json.dumps(dict(phase='canary',status=first['status'],private_reasoning_tokens=((first.get('usage') or {}).get('output_tokens_details') or {}).get('reasoning_tokens'),output_characters=first.get('output_characters'))),flush=True)
 if first['status']!='received' or ((first.get('usage') or {}).get('output_tokens_details') or {}).get('reasoning_tokens',0)!=0:write(O/'RUN_FINISHED.json',dict(phase='stopped_after_canary',time=now(),result_status=first['status']));return
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  it=iter(pending[1:]);active={};stop=False
  for _ in range(2):
   r=next(it,None)
   if r:active[pool.submit(collect,r,key,graphs,module.score)]=r['call_id']
  while active:
   done,_=concurrent.futures.wait(active,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    active.pop(f);res=f.result();print(json.dumps(dict(phase='call_finished',call_id=res['call_id'],status=res['status'],characters=res.get('output_characters'))),flush=True);stop|=res['status']!='received'
   if not stop:
    for _ in done:
     r=next(it,None)
     if r:active[pool.submit(collect,r,key,graphs,module.score)]=r['call_id']
 counts=collections.Counter(json.loads(p.read_text())['status'] for p in (O/'calls').glob('*/result.json'));write(O/'RUN_FINISHED.json',dict(phase='finished' if not stop else 'stopped_on_error',time=now(),counts=dict(counts)));print(json.dumps(dict(phase='finished',counts=dict(counts))),flush=True)
if __name__=='__main__':main()
