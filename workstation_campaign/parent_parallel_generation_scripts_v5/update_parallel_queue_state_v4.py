from datetime import datetime,timezone
import hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');C=R/'workstation_campaign';L=R/'openscience_workstation_lab'
load=lambda path:json.loads(path.read_text());sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
utc=datetime.now(timezone.utc).isoformat();proof_path=C/'current_actual_six_gpu_generation_v10.json';proof=load(proof_path)
state=load(R/'grpo_workstation_lab/orchestration/state.json');active=[x for x in state['active_lab_jobs'] if x['gpu_uuids']]
repeat=next(x for x in active if x['id'].startswith('AGENTICFP8REPEAT32K5090V1F'))
secondary=next(x for x in active if x['id'].startswith('AGENTICFP8COMP32KV1'))
number=int(secondary['id'][-2:]);secondary_manifest=load(L/f'configs/agentic_fp8_competition32k_v1_{number:02d}.json')
repeat_rows=load(L/'experiments/REPEAT5090QUEUEV1_CPU1/prospective_queue_v1.json')['remaining_tasks'];current=next(x for x in repeat_rows if x['run_id']==repeat['id'])
completed=[]
for folder in sorted((L/'experiments/REPEAT5090QUEUEV1_CPU1').glob('slot_*')):
    if not (folder/'terminal.json').exists():continue
    row=load(folder/'attempt.json')['row'];terminal=load(folder/'terminal.json')
    completed.append(dict(slot=row['slot'],seed=row['seed'],canonical_task_number=row['canonical_task_number'],instance_id=row['instance_id'],verifier_resolved=(terminal.get('task_result') or {}).get('verification',{}).get('resolved'),terminal_receipt_sha256=sha(folder/'terminal.json')))
plan=load(C/'parallel_plan_v1.json');plan['updated_utc']=utc
first,second=plan['gpu_groups']
first.update(current_job=repeat['id'],current_caller=repeat['id'],current_state='reviewed_automatic_seeded_queue_generating',completed_seeded_attempts=completed,prepared_next_job=next((x['run_id'] for x in repeat_rows if x['slot']==current['slot']+1),None))
second.update(current_job=secondary['id'],current_caller=secondary['id'],canonical_task_number=number,instance_id=secondary_manifest['task_id'],current_state='original_task_live_secondary7_automatically_waiting',prepared_next_job=f'AGENTICFP8COMP32KV1{number+1:02d}',ready_work='Reviewed SecondaryV7 waits for exact original child cleanup; durable actor identity handles automatic Docker removal. Untouched original task approvals preserved.',completed_job='AGENTICFP8COMP32KV109')
plan['latest_actual_parallel_observation']=str(proof_path.relative_to(R));plan['latest_actual_parallel_observation_sha256']=sha(proof_path)
plan['measurement_policy']='Latest actual call-spanning sample binds both originals and all6 GPU workers at100%; includes separate honest tool-idle observation and thirty-second samples. Single generation sample is not whole-task utilization.'
plan['automatic_queue_proofs']['secondary_queue']=dict(path='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV7_CPU1/parent_authorization_v1.json',sha256=sha(L/'experiments/SECONDARYCOHORTQUEUEV7_CPU1/parent_authorization_v1.json'),original_controller_owner_path='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV7/parent_queue_owned_v1.json')
plan['automatic_queue_proofs']['actual_six_GPU_generation']=dict(path=str(proof_path.relative_to(R)),sha256=sha(proof_path))
plan['prepared_secondary_queue_packet']='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV7_CPU1/candidate_package.json'
plan['controller_expiry_policy']='Repeat5090 controller3621690 seconds; SecondaryV7 controller196260 seconds covers original9 plus12 task bounds. Finish current tasks/verifiers and yield only when an exact six-GPU primary job is concretely ready.'
plan['six_gpu_drain'].update(current_ready=False,current_job=None,missing=['Capacity2 root-controlsV2 independent supplement and fresh root all-six drain/admission remain required; original92-source main approval/fullmodelhash remain valid. Numerical replay4 still fails optimizer qualification.'],prepared_root_external_controls_plan_path='grpo_workstation_lab/experiments/BF16CONTEXT32KBACKWARD2/parent_external_controls_plan_v2.json',prepared_root_external_controls_plan_sha256=sha(R/'grpo_workstation_lab/experiments/BF16CONTEXT32KBACKWARD2/parent_external_controls_plan_v2.json'))
write(C/'parallel_plan_v1.json',plan)
registry=load(C/'registry.json');registry['updated_utc']=utc;registry['active_campaign_gpu_jobs_at_last_reconciliation']=[x['id'] for x in active]
for track in registry['tracks']:
    if track['id']=='G1_GRPO_REPRODUCTION':
        track['gpu_job_status']='Actual all6 generation100% in latest original-owner/call-spanning sample; numerical policy/backward/update/K6 remain open.'
        track['next_gate']='Approve Capacity2 concrete root-controlsV2, then exact all6 natural predecessor cleanup/fresh admission; numerical replay4 repair before optimizer/K6.'
registry['current_controller_original_owners']={'repeat5090':load(L/'experiments/REPEAT5090QUEUEV1/parent_queue_owned_v1.json'),'secondary4090':load(L/'experiments/SECONDARYCOHORTQUEUEV7/parent_queue_owned_v1.json')}
registry['latest_queue_cleanup_repair']=dict(original8_root_supplement_path='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUERECOVERY1_CPU1/parent_original8_terminal_actor_supplement_v1.json',original_empty_receipt_preserved=True,secondary7_review_sha256=sha(L/'reports/secondary_cohort_queue_v7_independent_prelaunch_review_v1.json'),strict_actor_binding_fix=True)
write(C/'registry.json',registry)
write(C/'current_parallel_dispatch_v4.json',dict(utc=utc,actual_generation_proof=str(proof_path.relative_to(R)),actual_generation_proof_sha256=sha(proof_path),secondary_original_controller=registry['current_controller_original_owners']['secondary4090'],repeat_original_controller=registry['current_controller_original_owners']['repeat5090'],current_GPU_jobs=[x['id'] for x in active],repeat_completed=completed,original9_to10_automatic_dispatch=True,original8_empty_cleanup_receipt_preserved=True,combined_token_ceiling=32768,parent_plus_actor_CPU=22,parent_plus_actor_RAM_GiB=212,Docker_slots=2,unrelated_GPU6_untouched=True,full_reproduction_still_open=True))
paragraph=f'''## Current state — {utc}

The latest saved generation sample at {proof['utc']} records 100% utilization on all three RTX 5090s and all three campaign RTX 4090s. Both model calls span the query, and all six original GPU workers are bound to their owners. See `workstation_campaign/current_actual_six_gpu_generation_v10.json`. Seven samples over 30 seconds also showed 100% on each card. These are observed generation windows; shell commands, model loading and verification still create gaps.

The 4090 queue actually stopped after canonical #8 `requests_7505` passed: its Docker actor had automatically disappeared before outer cleanup, leaving an empty actor-ID receipt. Root preserved that receipt, recovered the original full ID from the bound runner log, proved original task/controller/actor/GPU/port cleanup, and started original #9 `fastapi_14492` once under its existing review. #9 passed. Independently reviewed SecondaryV7 now runs with the strict actor-binding repair and automatically dispatched canonical #{number} `{secondary_manifest['task_id']}`. Its original controller is PID 699045, Invocation 3c6cc54438e8492bb7b3d34dc787f993, with a 196260-second bound covering the remaining task limits. V6's rejected parser candidate remains preserved and was never launched.

The independent 5090 seeded queue has {len(completed)} completed attempts and currently runs slot {current['slot']} on canonical #{current['canonical_task_number']} `{current['instance_id']}`. Each completed outcome and seed is saved. The completed-call budget audit covers 341 calls from the first six repeats and canonical #7/#8/#9 with zero exact-input, requested-output or completed combined-budget violations. The ceiling remains 32768 tokens for input, reasoning and output together. Early repeat passes do not establish pass@20 or a matched causal quality change.

Both GPU groups and CPU controllers run independently. Parent units plus the two external 8GiB/2CPU actors reserve 22 CPU threads and 212GiB. GPU6 remains unrelated and untouched. Original observations and failures are preserved.

Capacity2's synthetic32k main has its existing conditional independent approval and full checkpoint hash. Root-controlsV1 was rejected after the predecessor state changed. Concrete root-controlsV2 now binds original receipts directly, the repaired actor parser, adaptive V7 owners and effective telemetry bounds; independent review is pending while GPU tasks compute. No new ready/drain signal, actual32k backward, optimizer or K6 qualification is claimed. Numerical replay4 still fails the update gate. Full reproduction, update/export/sync/resume/pilot and final comparison remain open.

Earlier entries below are historical.

'''
for path in [C/'STATUS.md',C/'SCHEDULE.md',R/'grpo_workstation_lab/STATUS.md',R/'grpo_workstation_lab/PLAN.md',L/'STATUS.md']:
    path.write_text(paragraph+path.read_text())
print(json.dumps(dict(updated_utc=utc,current_GPU_jobs=[x['id'] for x in active],completed_repeat_attempts=len(completed),controller7_actual_dispatch=True,goal_status='active')))
