from pathlib import Path
from datetime import datetime,timezone
import json,sys
R=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(R/'grpo_workstation_lab/orchestration'))
import qatservicev90_eval_parent_support_v1 as p
L=R/'openscience_workstation_lab';rows=[]
for name in [*[f'AGENTICFP8REPEAT32K5090V1F01A{i:02d}' for i in range(1,7)],'AGENTICFP8COMP32KV107','AGENTICFP8COMP32KV108','AGENTICFP8COMP32KV109']:
    artifact=L/'experiments'/name;receipt=json.loads((artifact/'receipt.json').read_text());requests=completed=0;peak=0;faults=[]
    with (artifact/'episode/context_requests.jsonl').open() as file:
        for line in file:
            row=json.loads(line);requests+=1
            if row['input_tokens']!=len(row['input_token_ids']):faults.append('exact input token count mismatch')
            if row['input_tokens']+row['max_tokens']>32768:faults.append('reserved combined budget exceeded')
            if row['max_tokens']!=min(16384,32768-row['input_tokens']-256):faults.append('dynamic output reservation differs')
    with (artifact/'episode/llm_requests.jsonl').open() as file:
        for line in file:
            row=json.loads(line)
            if row['event']!='model_call_completed':continue
            completed+=1;usage=row.get('usage') or {};total=usage.get('total_tokens')
            if isinstance(total,int):peak=max(peak,total)
            if isinstance(total,int) and total>32768:faults.append('completed combined token ceiling exceeded')
    result=receipt.get('task_result') or {}
    rows.append(dict(id=name,receipt_sha256=p.sha(artifact/'receipt.json'),task_id=result.get('instance_id'),seed=(result.get('sampling') or {}).get('seed'),status=receipt['status'],verifier_resolved=(result.get('verification') or {}).get('resolved'),context_requests=requests,completed_model_calls=completed,peak_completed_combined_tokens=peak,faults=faults))
out=R/'workstation_campaign/current_completed_queue_budget_audit_v10.json'
p.create(out,dict(utc=datetime.now(timezone.utc).isoformat(),rows=rows,combined_ceiling=32768,output_reservation=256,scope='Completed calls and exact captured prompt IDs; six repeat outcomes are early results, not pass@20 or causal quantization evidence.'))
print(json.dumps(dict(path=str(out),rows=len(rows),completed_calls=sum(x['completed_model_calls'] for x in rows),faults=sum(len(x['faults']) for x in rows),verifier_outcomes=[(x['id'],x['verifier_resolved']) for x in rows])))
