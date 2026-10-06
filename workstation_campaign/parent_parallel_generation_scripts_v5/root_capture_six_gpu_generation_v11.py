from pathlib import Path
from datetime import datetime,timezone
import json,sys,hashlib,subprocess,time
R=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(R/'grpo_workstation_lab/orchestration'))
import qatservicev90_eval_parent_support_v1 as p
ops=p.Ops()
def owner(relative):
 x=json.loads((R/relative).read_text());y=p.identity(ops,x['unit'],x.get('allowed_cmdlines',[x['cmdline']]),invocation=x['invocation_id'])
 assert (y['main_pid'],y['main_start_ticks'])==(x['main_pid'],x['main_start_ticks']);return y
def spanning(relative,start,end):
 data=(R/relative).read_bytes();calls={}
 for line in data.decode().splitlines():
  x=json.loads(line);calls[x['call_id']]=x
 rows=[{k:x.get(k) for k in ('call_id','started_at','finished_at','status','requested_parameters','forwarded_parameters','usage')} for x in calls.values() if x.get('started_at','z')<=start and (not x.get('finished_at') or x['finished_at']>=end)]
 if not rows:raise RuntimeError('No generation call spanning the sample')
 return {'path':relative,'read_sha256':hashlib.sha256(data).hexdigest(),'calls':rows,'events':len(data.decode().splitlines())}
a=owner('openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_008/original_owned.json')
b=owner('openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV7_CPU1/task_10/original_owned.json')
for attempt in range(12):
 start=datetime.now(timezone.utc).isoformat();raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=8);end=datetime.now(timezone.utc).isoformat()
 samples=[]
 for line in raw.splitlines():
  index,uuid,name,usage,memory=[x.strip() for x in line.split(',')];samples.append({'index':int(index),'uuid':uuid,'name':name,'utilization_percent':int(usage),'memory_used_MiB':int(memory)})
 try:
  assert all(x['utilization_percent']>0 for x in samples if x['index']<6)
  first=spanning('openscience_workstation_lab/experiments/AGENTICFP8REPEAT32K5090V1F01A08/episode/llm_requests.jsonl',start,end)
  second=spanning('openscience_workstation_lab/experiments/AGENTICFP8COMP32KV110/episode/llm_requests.jsonl',start,end)
  break
 except (AssertionError,RuntimeError):
  if attempt==11:raise
  time.sleep(5)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8);workers=[]
for line in apps.splitlines():
 uuid,pid=[x.strip() for x in line.split(',')];sample=next(x for x in samples if x['uuid']==uuid)
 if sample['index']==6:continue
 expected=a if sample['index'] in (0,1,5) else b
 assert int(pid) in ops.cgroup_pids(expected['control_group'])
 workers.append({'gpu_uuid':uuid,'physical_index':sample['index'],'pid':int(pid),'start_ticks':ops.start_ticks(int(pid)),'original_invocation_id':expected['invocation_id']})
assert {x['physical_index'] for x in workers}==set(range(6))
# Recheck the exact main owners after observing workers.
assert owner('openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_008/original_owned.json')==a
assert owner('openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV7_CPU1/task_10/original_owned.json')==b
result={'utc':end,'sample_interval_start_utc':start,'sample_interval_end_utc':end,'qualified_actual_six_GPU_generation':True,'gpu_samples':samples,'seeded5090_original_owner':a,'secondary4090_original_owner':b,'seeded5090_generation_spanning_sample':first,'secondary4090_generation_spanning_sample':second,'original_worker_bindings':workers,'context_combined_tokens':32768,'measurement_scope':'Single contended generation sample, not sustained average utilization or matched quality improvement.','unrelated_GPU6_untouched':True}
out=R/'workstation_campaign/current_actual_six_gpu_generation_v11.json';p.create(out,result)
print(json.dumps({'artifact':str(out),'sample_utc':end,'gpu_utilization':[(x['index'],x['utilization_percent']) for x in samples],'original_calls_spanning_sample':[len(first['calls']),len(second['calls'])]}))
