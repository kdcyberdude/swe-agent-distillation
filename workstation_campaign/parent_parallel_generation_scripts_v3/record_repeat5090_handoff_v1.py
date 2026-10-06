from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
OUT = ROOT/'openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1'
sys.path.insert(0,str(ROOT/'grpo_workstation_lab/orchestration'))
import qatservicev90_eval_parent_support_v1 as parent
import lease_run_parallel_v1 as lease

def load(path):
    return json.loads(path.read_text())
first = ROOT/'openscience_workstation_lab/experiments/AGENTICFP8REPEAT32K5090V1F01A01'
saved = load(OUT/'slot_001/original_owned.json')
terminal = parent.terminal_owned(parent.Ops(),saved)
receipt = load(first/'receipt.json')
assert receipt['status'] == 'task_and_verifier_complete'
assert receipt['task_result']['verification']['resolved'] is True
assert receipt['cleanup_state'] == 'owned_containers_removed' and receipt['remaining_owned_container_ids'] == [] and not receipt['monitor_faults']
for cid in receipt['owned_container_ids']:
    assert len(cid) == 64
    result = subprocess.run(['docker','inspect',cid],capture_output=True,text=True,timeout=8)
    assert result.returncode and 'no such object' in result.stderr.lower()
finished = [json.loads(line) for line in (first/'episode/llm_requests.jsonl').read_text().splitlines() if json.loads(line).get('event') == 'model_call_completed']
assert len(finished) == 41 and all(row['status'] == 200 for row in finished)
assert max(row['usage']['total_tokens'] for row in finished) <= 32768
state = load(lease.STATE)
old_lease = [row for row in state['leases'] if row['id'] == 'AGENTICFP8REPEAT32K5090V1F01A01']
assert len(old_lease) == 1 and old_lease[0]['main_pid_at_launch'] == str(saved['main_pid']) and old_lease[0].get('ended_utc')
assert not any(row['id'] == old_lease[0]['id'] for row in state['active_lab_jobs'])
next_owner = load(OUT/'slot_002/original_owned.json')
actual = parent.identity(parent.Ops(),next_owner['unit'],[next_owner['cmdline']],invocation=next_owner['invocation_id'])
assert actual == next_owner
attempt = load(OUT/'slot_002/attempt.json')
next_folder = ROOT/'openscience_workstation_lab/experiments/AGENTICFP8REPEAT32K5090V1F01A02'
events = [json.loads(line) for line in (next_folder/'episode/llm_requests.jsonl').read_text().splitlines()]
first_call = next(row for row in events if row['event'] == 'model_call_started')
assert first_call['forwarded_parameters']['seed'] == 2026093001
finished_time = datetime.fromisoformat(receipt['finished_utc'])
dispatch_time = datetime.fromisoformat(attempt['utc'])
call_time = datetime.fromisoformat(first_call['started_at'])
result = dict(utc=datetime.now(timezone.utc).isoformat(), status='actual_first_repeat_complete_and_second_dispatched_automatically', canonical_task_number=2, instance_id='rich_3676', first_seed=2026093000, next_seed=2026093001, original_first_owner=saved, first_terminal=terminal, first_receipt_sha256=parent.sha(first/'receipt.json'), controller_terminal_receipt_sha256=parent.sha(OUT/'slot_001/terminal.json'), original_actor_fullIDs_absent=receipt['owned_container_ids'], first_model_calls=41, first_http_errors=0, first_peak_actual_combined_tokens=max(row['usage']['total_tokens'] for row in finished), first_external_verifier=receipt['task_result']['verification'], first_actor_elapsed_seconds=receipt['task_result']['elapsed_seconds'], first_full_attempt_elapsed_seconds=receipt['elapsed_seconds'], first_finished_utc=receipt['finished_utc'], next_dispatched_utc=attempt['utc'], next_first_generation_call_utc=first_call['started_at'], terminal_to_next_dispatch_seconds=(dispatch_time-finished_time).total_seconds(), dispatch_to_first_generation_call_seconds=(call_time-dispatch_time).total_seconds(), next_original_owner=next_owner, exact_first_lease_reconciled=True, no_task_retry=True, combined_context_limit=32768, interpretation='One seeded32k FP8 attempt passed; insufficient for pass@20 or a matched causal quality claim. First attempt terminal and actor cleanup were rechecked after actual automatic successor admission.')
parent.create(OUT/'parent_actual_handoff_001_to_002_v1.json',result)

source = Path('/tmp/capture_six_gpu_generation_v3.py').read_text()
source = source.replace('slot_001/original_owned.json','slot_002/original_owned.json').replace('AGENTICFP8REPEAT32K5090V1F01A01','AGENTICFP8REPEAT32K5090V1F01A02').replace('current_actual_six_gpu_generation_v3.json','current_actual_six_gpu_generation_v5.json')
with Path('/tmp/capture_six_gpu_generation_v5.py').open('x') as file:
    file.write(source)
subprocess.run(['/usr/bin/python3','/tmp/capture_six_gpu_generation_v5.py'],check=True,timeout=70)
print(json.dumps(dict(handoff_path=str(OUT/'parent_actual_handoff_001_to_002_v1.json'), terminal_to_dispatch_seconds=result['terminal_to_next_dispatch_seconds'], dispatch_to_generation_seconds=result['dispatch_to_first_generation_call_seconds'])))
