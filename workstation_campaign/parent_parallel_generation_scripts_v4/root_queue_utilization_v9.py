from pathlib import Path
from datetime import datetime,timezone
import json,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe')
sys.path.insert(0,str(R/'grpo_workstation_lab/orchestration'))
import qatservicev90_eval_parent_support_v1 as p
ops=p.Ops();samples=[]
for sample in range(7):
    state=json.loads((R/'grpo_workstation_lab/orchestration/state.json').read_text())
    active=[x for x in state['active_lab_jobs'] if x['gpu_uuids']]
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=8)
    rows=[]
    for line in raw.splitlines():
        i,u,v,m=[s.strip() for s in line.split(',')]
        rows.append(dict(index=int(i),uuid=u,utilization_percent=int(v),memory_MiB=int(m)))
    calls=[]
    for job in active:
        path=Path(job['artifact_root'])/'episode/llm_requests.jsonl'
        events=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        latest={}
        for event in events:latest[event['call_id']]=event
        pending=[dict(call_id=e['call_id'],started_at=e.get('started_at')) for e in latest.values() if e.get('event')=='model_call_started']
        calls.append(dict(id=job['id'],main_pid_at_launch=job['main_pid_at_launch'],unit_properties=ops.show(job['unit']),pending_calls=pending,last_event_utc=events[-1].get('timestamp_utc') if events else None))
    samples.append(dict(utc=datetime.now(timezone.utc).isoformat(),gpu_rows=rows,active_calls=calls))
    if sample<6:time.sleep(5)
means={str(i):sum(next(x['utilization_percent'] for x in s['gpu_rows'] if x['index']==i) for s in samples)/len(samples) for i in range(6)}
out=R/'workstation_campaign/current_gpu_queue_utilization_v9.json'
p.create(out,dict(samples=samples,mean_utilization_percent=means,combined_token_ceiling=32768,scope='Seven five-second samples; includes tool gaps; not whole-task utilization.',unrelated_GPU6_untouched=True))
print(json.dumps(dict(path=str(out),means=means,last_pending_calls=[(x['id'],len(x['pending_calls'])) for x in samples[-1]['active_calls']])))
