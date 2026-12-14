"""Authorized Luna-low replication: exact frozen prompts, bounded independent API calls."""
import argparse,collections,concurrent.futures,datetime,fcntl,hashlib,importlib.util,json,os,time,urllib.error,urllib.request
from pathlib import Path
B=Path(__file__).resolve().parent;O=B.parent/'luna_low_ordering_1620_20261031';ORIGINAL=B.parent/'fixed_neutral_order_1620_historical_prompt';ENDPOINT='https://api.openai.com/v1/responses';MODEL='gpt-6-luna'
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');temp.replace(path)
def load():
 rows=[json.loads(s) for s in (O/'manifest.jsonl').read_text().splitlines()];p=json.loads((O/'protocol.json').read_text());assert len(rows)==1620 and digest(rows)==p['manifest_sha256'];assert len({r['call_id'] for r in rows})==1620
 for r in rows:
  q=r['request'];assert q['model']==MODEL and q['reasoning']=={'effort':'low'} and q['max_output_tokens']==5000 and q['store'] is False and q['service_tier']=='default';assert 'temperature' not in q and 'tools' not in q and len(q['input'])==2;assert digest(q)==r['request_sha256']
 return rows,p
def access(key):
 result=dict(checked_at=now(),model=MODEL,endpoint='https://api.openai.com/v1/models/'+MODEL,request_contains_graph_data=False,model_generations=0)
 try:
  req=urllib.request.Request(result['endpoint'],headers={'Authorization':'Bearer '+key,'Accept':'application/json'})
  with urllib.request.urlopen(req,timeout=30) as response:body=json.loads(response.read());result.update(status='accessible',http_status=response.status,model_id=body.get('id'),request_id=response.headers.get('x-request-id'))
  assert result['model_id']==MODEL
 except urllib.error.HTTPError as e:result.update(status='http_error',http_status=e.code,error_body=e.read().decode(errors='replace').replace(key,'[REDACTED]')[:2000])
 except Exception as e:result.update(status='access_error',error_type=type(e).__name__,error=str(e).replace(key,'[REDACTED]'))
 write(O/'MODEL_ACCESS.json',result);print(json.dumps(result),flush=True);return result

def collect(row,key,graph,scorer):
 folder=O/'calls'/row['call_id'];folder.parent.mkdir(exist_ok=True)
 try:folder.mkdir()
 except FileExistsError:return dict(status='already_reserved',call_id=row['call_id'])
 write(folder/'manifest_row.json',row);write(folder/'request.json',row['request']);write(folder/'STARTED.json',dict(started_at=now(),pid=os.getpid(),request_sha256=row['request_sha256']))
 result={k:row[k] for k in ['call_id','source_call_id','graph_id','policy','label','repeat','order_sha256','messages_sha256','request_sha256']};result.update(started_at=now(),status='transport_error',requested_model=MODEL,requested_effort='low');started=time.monotonic();output=''
 try:
  req=urllib.request.Request(ENDPOINT,data=json.dumps(row['request'],ensure_ascii=False).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','X-Client-Request-Id':row['call_id']},method='POST')
  with urllib.request.urlopen(req,timeout=600) as response:
   result['http_status']=response.status;result['request_id']=response.headers.get('x-request-id');raw=response.read();write(folder/'http_metadata.json',dict(status=response.status,request_id=result['request_id'],received_at=now(),rate_limit_headers={k:v for k,v in response.headers.items() if k.lower().startswith('x-ratelimit-')}))
  body=json.loads(raw);write(folder/'response.json',body);returned_model=body.get('model','');assert returned_model==MODEL or returned_model.startswith(MODEL+'-'),'Unexpected returned model; no substitution accepted'
  result.update(response_model=returned_model,response_id=body.get('id'),response_status=body.get('status'),incomplete_details=body.get('incomplete_details'),usage=body.get('usage'),service_tier=body.get('service_tier'))
  output=''.join(c.get('text','') for item in body.get('output',[]) if item.get('type')=='message' for c in item.get('content',[]) if c.get('type')=='output_text');result['finish_reason']='length' if body.get('status')=='incomplete' and (body.get('incomplete_details') or {}).get('reason')=='max_output_tokens' else 'stop' if body.get('status')=='completed' else None
  if body.get('status') in ['completed','incomplete']:result.update(status='received',**scorer(output,graph,row['label']))
  else:result.update(status='response_failed',response_error=body.get('error'))
 except urllib.error.HTTPError as e:
  message=e.read().decode(errors='replace').replace(key,'[REDACTED]');(folder/'error_body.txt').write_text(message);result.update(status='http_error',http_status=e.code)
 except Exception as e:result.update(status='transport_or_protocol_error',error_type=type(e).__name__,error=str(e).replace(key,'[REDACTED]'))
 (folder/'output.txt').write_text(output);result.update(ended_at=now(),elapsed_seconds=time.monotonic()-started,output_characters=len(output),output_sha256=hashlib.sha256(output.encode()).hexdigest());write(folder/'result.json',result);return result

def status(rows,phase='inspection'):
 counts=collections.Counter();usage=collections.Counter();models=collections.Counter()
 for r in rows:
  folder=O/'calls'/r['call_id'];p=folder/'result.json'
  if not p.exists():counts['reserved_or_running' if folder.exists() else 'not_attempted']+=1;continue
  result=json.loads(p.read_text());counts[result['status']]+=1
  if result.get('response_model'):models[result['response_model']]+=1
  for k in ['input_tokens','output_tokens','total_tokens']:usage[k]+=(result.get('usage') or {}).get(k,0)
 result=dict(updated_at=now(),phase=phase,pid=os.getpid(),planned=1620,counts=dict(counts),usage=dict(usage),response_models=dict(models),all_received=counts['received']==1620,technical_errors=sum(n for k,n in counts.items() if k not in ['received','not_attempted','reserved_or_running']));write(O/'STATUS.json',result);return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--execute',action='store_true');ap.add_argument('--status',action='store_true');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--max-calls',type=int,default=1620);args=ap.parse_args();assert 1<=args.workers<=4 and 1<=args.max_calls<=1620;rows,protocol=load()
 if args.status:print(json.dumps(status(rows),indent=2));return
 if not args.preflight and not args.execute:print(json.dumps(dict(status='dry_run',planned=1620,model=MODEL,reasoning_effort='low',model_calls=0)));return
 key=os.environ.get('OPENAI_API_KEY');assert key,'OPENAI_API_KEY is absent';assert not os.environ.get('OPENAI_BASE_URL'),'Custom endpoint not authorized by this frozen protocol'
 if args.preflight:access(key);return
 lock=(O/'RUNNING.lock').open('a+')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('Another runner holds the OS lock; no requests sent.')
 lock.seek(0);lock.truncate();lock.write(json.dumps(dict(pid=os.getpid(),started_at=now())));lock.flush()
 spec=importlib.util.spec_from_file_location('frozen_scoring',ORIGINAL/'experiment.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e);graphs={g['graph_id']:g for g in json.loads((O/'graphs.json').read_text())};pending=[r for r in rows if not (O/'calls'/r['call_id']).exists()][:args.max_calls];write(O/'RUN_STARTED.json',dict(pid=os.getpid(),started_at=now(),new_calls_scheduled=len(pending),workers=args.workers,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest()))
 if not pending:print(json.dumps(status(rows,'no_unattempted_calls')));return
 # First scheduled cell is the canary and remains part of the1620,not an extra experiment.
 first=collect(pending[0],key,graphs[pending[0]['graph_id']],e.score);print(json.dumps(status(rows,'canary_finished')),flush=True)
 if first['status']!='received':print('Canary did not return a valid Luna API response; batch not dispatched.',flush=True);return
 stopped=False;done_count=1
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  it=iter(pending[1:]);futures={}
  for _ in range(args.workers):
   row=next(it,None)
   if row:futures[pool.submit(collect,row,key,graphs[row['graph_id']],e.score)]=row['call_id']
  last_heartbeat=0
  while futures:
   done,_=concurrent.futures.wait(futures,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    futures.pop(f);result=f.result();done_count+=1
    if result['status']!='received':stopped=True;print('Technical error; stopping new dispatch:',result['call_id'],result['status'],flush=True)
   if not stopped:
    for _ in done:
     row=next(it,None)
     if row:futures[pool.submit(collect,row,key,graphs[row['graph_id']],e.score)]=row['call_id']
   if time.monotonic()-last_heartbeat>=30 or done_count%20==0:
    report=status(rows,'running' if not stopped else 'draining_after_error');print(json.dumps(report),flush=True);last_heartbeat=time.monotonic()
 report=status(rows,'finished' if not stopped else 'stopped_on_technical_error');write(O/'RUN_FINISHED.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
